from __future__ import absolute_import
from __future__ import print_function

import os
import sys
import argparse

from sumolib import checkBinary
import traci

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical

import pickle
import pandas as pd
import numpy as np

import matplotlib
import matplotlib.pyplot as plt

import math
import random
from collections import namedtuple, deque
from itertools import count

# https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html

plt.ion()
# https://medium.com/geekculture/actor-critic-implementing-actor-critic-methods-82efb998c273
# https://github.com/chengxi600/RLStuff/blob/master/Policy%20Gradients/REINFORCE.ipynb
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------- #

class neuralNetwork(nn.Module):
    def __init__(self, inputSize, outputSize, learningRate):
        super(neuralNetwork, self).__init__()
        self.inputSize = inputSize*5
        self.outputSize = outputSize
        self.actorLayer1 = nn.Linear(self.inputSize, 128)
        self.actorLayer2 = nn.Linear(128, 64)
        self.actorLayer3 = nn.Linear(64, 32)
        self.actorLayer4 = nn.Linear(32, self.outputSize)
        self.criticLayer1 = nn.Linear(32, 16)
        self.criticLayer2 = nn.Linear(16, 1)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.actorLoss = nn.CrossEntropyLoss()
        self.criticLoss = nn.HuberLoss()
        self.to(self.device)

    def forward(self, x):
        x = x.view(1, -1)
        x = F.leaky_relu(self.actorLayer1(x))
        x = F.leaky_relu(self.actorLayer2(x))
        x = F.leaky_relu(self.actorLayer3(x))
        actor = self.actorLayer4(x)
        x = F.leaky_relu(self.criticLayer1(x))
        critic = F.leaky_relu(self.criticLayer2(x))
        return actor, critic

BATCH_SIZE = 128
GAMMA = 0.99
EPS_START = 0.9
EPS_END = 0.05
EPS_DECAY = 1000
TAU = 0.005
LR = 1e-4

# ---------------------------------------------------------------------------------------------------------------------------------------------------------------- #

class loggingMetrics:
    def __init__(self):
        self.outputFile = "metrics.csv"
        self.dfGlobal = pd.DataFrame(columns=["step", "simulationTime", "avg_travel_time", "total_waiting_time", "departed_vehicles", "arrived_vehicles"])
        self.dfTLS = pd.DataFrame(columns=[]),
        self.dfRewardsIndividual = pd.DataFrame(columns=["step", "simulation_time", "trafficLight", "expected_reward", "actual_reward"])
        self.dfRewardsGlobal = pd.DataFrame(columns=["step", "simulation_time", "expected_global_reward", "actual_global_reward"])

    def logInfoGlobalData(self, step):
        newData = pd.Series({
        "step": step,
        "simulationTime": traci.simulation.getTime(),
        "avg_travel_time": 1,#traci.simulation.getTravelTime(),
        "total_waiting_time":2,
        "departed_vehicles":traci.simulation.getDepartedNumber(),
        "arrived_vehicles":traci.simulation.getArrivedNumber()
        })
        self.dfGlobal = pd.concat([self.dfGlobal, newData], ignore_index=True)

    def logTLSData(self, trafficLight):
        newData = {
        "traffic_light_ID": trafficLight,
        "simulationTime": traci.simulation.getTime()
        }
        self.dfTLS = self.dfTLS.concat(newData, ignore_index=True)

    def logGlobalRewards(self, step, expected, actual):
        newData = pd.Series({
            "step": step,
            "simulation_time": traci.simulation.getTime(),
            "expected_global_reward": expected,
            "actual_global_reward": actual
            })
        self.dfRewardsGlobal = pd.concat([self.dfRewardsGlobal, newData], ignore_index=True)

    def writeInfo(self):
        # self.dfGlobal.to_csv("globalMetrics.csv", index=True)
        self.dfRewardsGlobal.to_csv("globalRewards.csv", index=True)
        # self.dfTLS = self.dfTLS.sort_values("traffic_light_ID")
        # self.dfTLS.to_csv("TLSMetrics.csv", index=False)

# ---------------------------------------------------------------------------------------------------------------------------------------------------------------- #

class simulationControls:
    def __init__(self):
        self.parser = argparse.ArgumentParser(description='Command Line Interface')
        self.parser.add_argument('-c', '--config', type=str, help='Configuration File Location', default="0")
        self.parser.add_argument('-o', '--output', type=str, help='Output File Location', default="output.xml")
        self.parser.add_argument('-g', '--gui', type=str, help='GUI Toggle', default="False")
        self.parser.add_argument('-m', '--model', type=str, help='Name of the Model. You can use a pre-trained one.', default="model.pth")
        self.args = self.parser.parse_args()
        self.logMetsObj = loggingMetrics()
        self.sumoBinary = ""
        self.sumoConnection = []
        self.tools = ""
        self.step = 0
        self.startSimulation()

    def isConfigFile(self):
        if self.args.config == "0":
            print("Please add a Configuration file with the -c flag for the simulation to start.")
            return False
        elif self.args.config[-8:] != ".sumocfg":
            print("Not a valid configuration file. Sumo configuration files end with .sumocfg")
            return False
        return True

    def checkSimSettings(self):
        if 'SUMO_HOME' in os.environ:
            self.tools = os.path.join(os.environ['SUMO_HOME'], 'tools')
            sys.path.append(self.tools)
        else:
            print("Please declare environment variable 'SUMO_HOME'")
        if self.args.gui == "True":
            self.sumoBinary = checkBinary('sumo-gui')
        else:
            self.sumoBinary = checkBinary('sumo')
        if not self.isConfigFile():
            return False
        self.sumoConnection = [self.sumoBinary, "-c", self.args.config,  "--duration-log.statistics", "--tripinfo-output", self.args.output]
        print(self.sumoConnection)
        # exit(0)
        return True

    def startSimulation(self):
        # try:
        #     model = torch.load(self.args.model)
        # except:
        if self.checkSimSettings():
            try:
                print("Starting Simulation...")
                traci.start(self.sumoConnection)
            except Exception as e:
                sys.exit(f"Error: {e}")
        else:
            sys.exit("Exiting...")

    def nextStep(self):
        if traci.simulation.getMinExpectedNumber() > 0:
            print(f"Moving to the next step: Step {self.step + 1}")
            # self.logMetsObj.logInfoGlobalData(self.step)
            traci.simulationStep()
            self.step += 1
            return True
        else:
            print("Steps Completed")
            self.endSimulation()
            return False

    def updatePhase(self, trafficLight, newPhase):
        traci.trafficlight.setPhase(trafficLight, newPhase)

    def restartSimulation(self):
        self.endSimulation()
        self.startSimulation()

    def endSimulation(self):
        self.logMetsObj.writeInfo()
        print("Ending Simulation...")
        traci.close()

# ---------------------------------------------------------------------------------------------------------------------------------------------------------------- #

class TLSDataGenerator:
    def __init__(self):
        self.currState = None
        self.charToInt = dict()
        self.trafficLights = dict()
        self.trafficLightsAndLanes = dict()
        self.trafficLightsAndStates = dict()
        self.getLanesAndStates()

    def getLanesAndStates(self):
        print("\nGathering Information from Simulation Environment")
        self.charToInt = {'r': 0, 'R': 1, 'y': 2, 'Y': 3, 'g': 4, 'G': 5}
        self.trafficLights = traci.trafficlight.getIDList()
        for trafficLight in self.trafficLights:
            self.trafficLightsAndLanes[trafficLight] = list(traci.trafficlight.getControlledLanes(trafficLight))
            self.trafficLightsAndStates[trafficLight] = [i.state for i in traci.trafficlight.getAllProgramLogics(trafficLight)[0].phases]
        print("Information Gathered")

# ---------------------------------------------------------------------------------------------------------------------------------------------------------------- #

class ReplayMemory(object): # https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html

    def __init__(self, capacity):
        self.Transition = namedtuple('Transition', ('current_state', 'action', 'action_probability','next_state', 'expected_reward', 'completed'))
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        self.memory.append(self.Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)

# ---------------------------------------------------------------------------------------------------------------------------------------------------------------- #

class agent:
    def __init__(self, capacity=10000, batchSize=20, learningRate=0.001, gamma=0.99, epsilon=1.0, epsilonDecay=0.995, epsilonMin=0.01):
        self.sCObj = simulationControls()
        self.dGObj = TLSDataGenerator()
        self.qTable = dict()
        self.actor = dict()
        self.optimizer = dict()
        self.critic = dict()
        self.memories = dict()
        self.trafficLight = ""
        self.batchSize = batchSize
        self.capacity = capacity
        self.learningRate = learningRate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilonDecay = epsilonDecay
        self.currState = dict()
        self.nextState = dict()
        self.action = 0
        self.reward = 0
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.totalRewardActual = 0
        self.totalRewardExpected = 0
        self.cumulativeRewardActual = dict()
        self.cumulativeRewardExpected = dict()
        self.prevCriticPredicted = 0

    def getCurrentState(self, trafficLight):
        maxSpeed = []
        laneDensities = []
        laneLengths = []
        avgSpeeds = []
        lanes = self.dGObj.trafficLightsAndLanes[trafficLight]
        for lane in lanes:
            maxSpeed.append(traci.lane.getMaxSpeed(lane))
            laneDensities.append(traci.lane.getLastStepVehicleNumber(lane) / traci.lane.getLength(lane))
            laneLengths.append(traci.lane.getLength(lane))
            avgSpeeds.append(traci.lane.getLastStepMeanSpeed(lane))
        currentPhase = [self.dGObj.charToInt[char] for char in traci.trafficlight.getRedYellowGreenState(trafficLight)] # Get the current phase of the traffic signal

        # numVehicles = [traci.lane.getLastStepVehicleNumber(lane) for lane in lanes] # Get the number of vehicles for each lane or approach
        # vehiclesWaiting = [traci.lane.getLastStepHaltingNumber(lane) for lane in lanes] # Get the number of vehicles halted for each lane or approach
        # avgSpeeds = [traci.lane.getLastStepMeanSpeed(lane) for lane in lanes] # Get the average speed for each lane or approach
        # laneDensities = [traci.lane.getLastStepVehicleNumber(lane) / traci.lane.getLength(lane) for lane in lanes]
        # currentPhase = [self.dGObj.charToInt[char] for char in traci.trafficlight.getRedYellowGreenState(trafficLight)] # Get the current phase of the traffic signal
        currState = torch.tensor([maxSpeed, laneDensities, laneLengths, avgSpeeds, currentPhase], dtype=torch.float32, device=self.device) # Create a tensor containing the traffic state
        return currState

    def getReward(self, trafficLight): # fuel consumption, # CO2 emissions
        localParameters = sum(traci.lane.getWaitingTime(lane) + traci.lane.getCO2Emission(lane) + traci.lane.getFuelConsumption(lane) for lane in self.dGObj.trafficLightsAndLanes[trafficLight]) # Get the total wait time for all vehicles in the intersection controlled by the traffic light
        globalParameters = sum(traci.vehicle.getWaitingTime(vehicle) + traci.vehicle.getCO2Emission(vehicle) + traci.vehicle.getFuelConsumption(vehicle)  for vehicle in traci.vehicle.getIDList()) # Get the total wait time for all vehicles in the simulation
        alpha = 0.8
        reward = -1 * (alpha * localParameters + alpha * globalParameters) # Calculate the reward based on the weighted combination of wait time and emissions
        return reward

    def chooseAction(self, actionList):
        actionProbDist = Categorical(actionList)
        action = actionProbDist.sample()
        return action.item(), actionProbDist.log_prob(action)

    def setStepPhases(self):
        action = dict()
        actionRewards = dict()
        actionProbability = dict()
        criticPredicted = dict()
        for trafficLight in self.dGObj.trafficLights:
            actionRewards[trafficLight], criticPredicted[trafficLight] = self.actor[trafficLight](self.currState[trafficLight])
            actionProbabilities = F.softmax(actionRewards[trafficLight], dim=0)
            action[trafficLight], actionProbability[trafficLight] = self.chooseAction(actionProbabilities)
            self.sCObj.updatePhase(trafficLight, action[trafficLight])
        return action, actionProbability, actionRewards, criticPredicted

    def initialiseNN(self):
        # for i,  in enumerate(self.dGObj.trafficLights):
        for trafficLight in self.dGObj.trafficLights:
            self.actor[trafficLight] = neuralNetwork(len(self.dGObj.trafficLightsAndLanes[trafficLight]), len(self.dGObj.trafficLightsAndStates[trafficLight]), self.learningRate).to(self.device)
            self.optimizer[trafficLight] = optim.Adam(self.actor[trafficLight].parameters(), lr=self.learningRate)
            self.memories[trafficLight] = ReplayMemory(self.capacity)
            self.currState[trafficLight] = self.getCurrentState(trafficLight)
            self.cumulativeRewardActual[trafficLight] = 0
            self.cumulativeRewardExpected[trafficLight] = 0

    def getNextState(self):
        if self.sCObj.nextStep():
            for trafficLight in self.dGObj.trafficLights:
                self.nextState[trafficLight] = self.getCurrentState(trafficLight)
        else:
            for trafficLight in self.dGObj.trafficLights:
                self.memories[trafficLight].append(self.Transition(prevState[trafficLight], action[trafficLight], [], 0, True))

    def test(self):
        criticLoss = actionRewards[trafficLight].squeeze()[action[trafficLight]] + self.epsilonDecay * criticPredicted[trafficLight] - self.prevCriticPredicted
        advantage = self.actor[trafficLight].actorLoss(actionRewards[trafficLight], actualRewards[trafficLight])
        # advantage = self.actor[trafficLight].actorLoss(actionRewards[trafficLight].squeeze()[action[trafficLight]] + self.epsilonDecay * actualReward[trafficLight], actionRewards[action[trafficLight]])
        actorLoss = advantage * actionRewards[trafficLight]
        print(advantage)
        print(actorLoss)
        totalLoss = criticLoss.squeeze() + actorLoss
        totalLoss.backward()
        self.optimizer[trafficLight].step()

    def main(self):
        actualReward = dict()
        actualRewards = dict()
        action, actionProbability, actionRewards, criticPredicted = self.setStepPhases()

        self.getNextState()

        for trafficLight in self.dGObj.trafficLights:

            actualReward[trafficLight] = self.getReward(trafficLight)
            self.cumulativeRewardActual[trafficLight] += actualReward[trafficLight]

            actualRewards[trafficLight] = torch.zeros((1, actionRewards[trafficLight].size()[1]), dtype=torch.float32, device=self.device)
            # actualRewards[trafficLight][0][action[trafficLight]] = actualReward[trafficLight]

            self.optimizer[trafficLight].zero_grad()
            # print(action)
            # print(actionProbability)
            # print(actionRewards)
            # print(criticPredicted[trafficLight].squeeze())
            # print(actionRewards[trafficLight].squeeze()[action[trafficLight]])
            # # exit(0)
            # print("--\n",criticLoss.squeeze())
            # print(actionRewards[trafficLight])
            # print(actualRewards[trafficLight])
            # exit(0)

                                                                                # ('current_state', 'action', 'action_probability','next_state', 'expected_reward', 'completed')
            self.memories[trafficLight].push(self.currState[trafficLight], action[trafficLight], actionProbability[trafficLight], self.nextState[trafficLight], actionRewards[trafficLight][0][action[trafficLight]], False)
            self.optimize_model(trafficLight)

        # self.totalRewardActual = sum(self.cumulativeRewardActual[i] for i in cumulativeRewardActual)
        # self.stotalRewardExpected = sum(self.cumulativeRewardExpected[i] for i in cumulativeRewardExpected)
        # self.currState = self.nextState
        # self.epsilonDecay *=  self.epsilonDecay
        # self.prevCriticPredicted = criticPredicted

x = agent()
x.initialiseNN()
# x.getNextState()
epochs = 1
while epochs:
    epochs = epochs - 1
    while True:
        y = x.main()


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------- #

