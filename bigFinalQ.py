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

import csv
import xml.etree.ElementTree as ET

# https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html

plt.ion()
# https://medium.com/geekculture/actor-critic-implementing-actor-critic-methods-82efb998c273
# https://github.com/chengxi600/RLStuff/blob/master/Policy%20Gradients/REINFORCE.ipynb
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------- #

# class neuralNetwork(nn.Module):
#     def __init__(self, inputSize, outputSize):
#         super(neuralNetwork, self).__init__()
#         self.inputSize = inputSize*5
#         self.outputSize = outputSize
#         self.actorLayer1 = nn.Linear(self.inputSize, 128)
#         self.actorLayer2 = nn.Linear(128, 64)
#         self.actorLayer3 = nn.Linear(64, 32)
#         self.actorLayer4 = nn.Linear(32, self.outputSize)
#         self.criticLayer1 = nn.Linear(32, 16)
#         self.criticLayer2 = nn.Linear(16, 1)
#         self.timedLayer1 = nn.Linear(32, 8)
#         self.timedLayer2 = nn.Linear(8, 1)
#         self.actorLoss = nn.CrossEntropyLoss()
#         self.criticLoss = nn.HuberLoss()
#         self.to(self.device)

#     def forward(self, x):
#         x = x.view(1, -1)
#         x = F.leaky_relu(self.actorLayer1(x))
#         x = F.leaky_relu(self.actorLayer2(x))
#         x = F.leaky_relu(self.actorLayer3(x))
#         actor = self.actorLayer4(x)
#         y = F.leaky_relu(self.timedLayer1(x))
#         timePrediction = F.leaky_relu(self.timedLayer2(y))
#         x = F.leaky_relu(self.criticLayer1(x))
#         critic = F.leaky_relu(self.criticLayer2(x))
#         return actor, critic, timePrediction

class neuralNetwork(nn.Module):
    def __init__(self, inputSize, outputSize):
        super(neuralNetwork, self).__init__()
        self.inputSize = inputSize*5
        self.outputSize = outputSize
        self.actorLayer1 = nn.Linear(self.inputSize, 128)
        self.actorLayer2 = nn.Linear(128, 64)
        self.actorLayer3 = nn.Linear(64, 32)
        self.actorLayer4 = nn.Linear(32, self.outputSize)
        self.criticLayer1 = nn.Linear(32, 16)
        self.criticLayer2 = nn.Linear(16, 1)
        self.actorLoss = nn.CrossEntropyLoss()
        self.criticLoss = nn.HuberLoss()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------- #

class loggingMetrics:
    def __init__(self):
        self.outputFile = "metrics.csv"
        self.dfGlobal = pd.DataFrame(columns=["step", "simulationTime", "avg_travel_time", "total_waiting_time", "departed_vehicles", "arrived_vehicles"])
        self.dfTLS = pd.DataFrame(columns=[]),
        self.dfRewardsIndividual = pd.DataFrame(columns=["step", "simulation_time", "trafficLight", "expected_reward", "actual_reward"])
        self.dfRewardsGlobal = pd.DataFrame(columns=["step", "simulation_time", "expected_global_reward", "actual_global_reward"])
        self.rewards = []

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

    def test(self, totalEpisodeReward):
        self.rewards.append(totalEpisodeReward)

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
        self.parser.add_argument('-m', '--model', type=str, help='Location of the Model. You can use a pre-trained one.', default="model.pth")
        self.args = self.parser.parse_args()
        self.logMetsObj = loggingMetrics()
        self.sumoBinary = ""
        self.sumoConnection = []
        self.tools = ""
        self.step = 0
        self.maxSteps = 0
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
        return True

    def getStartAndEndTimes(self):
        tree = ET.parse(self.args.config)
        root = tree.getroot()
        beginTime = int(root.find('time').find('begin').attrib['value'])
        endTime = int(root.find('time').find('end').attrib['value'])
        self.maxSteps = endTime - beginTime

    def startSimulation(self):
        if self.checkSimSettings():
            try:
                print("Starting Simulation...")
                traci.start(self.sumoConnection)
                self.getStartAndEndTimes()
            except Exception as e:
                sys.exit(f"Error: {e}")
        else:
            sys.exit("Exiting...")

    def nextStep(self):
        # if traci.simulation.getMinExpectedNumber() > 0:
        if self.step < self.maxSteps:
            print(f"Moving to the next step: Step {self.step + 1}")
            traci.simulationStep()
            self.step += 1

            return True
        else:
            print("Steps Completed")
            self.endSimulation()
            self.step = 0
            return False

    def updatePhase(self, trafficLight, newPhase):
        print("Updating Phases")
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
        self.charToInt = dict()
        self.trafficLights = dict()
        self.trafficLightsAndLanes = dict()
        self.trafficLightsAndStates = dict()
        self.getLanesAndStates()

    def getLanesAndStates(self):
        print("\nGathering Information from Simulation Environment")
        self.charToInt = {'r': 0, 'R': 1, 'y': 2, 'Y': 3, 'g': 4, 'G': 5, 's': 2}
        self.trafficLights = traci.trafficlight.getIDList()
        for trafficLight in self.trafficLights:
            print(trafficLight)
            self.trafficLightsAndLanes[trafficLight] = list(traci.trafficlight.getControlledLanes(trafficLight))
            self.trafficLightsAndStates[trafficLight] = [[self.charToInt[j] for j in i.state] for i in traci.trafficlight.getAllProgramLogics(trafficLight)[0].phases]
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

class actorCritic:
    def __init__(self, capacity=10000, batchSize=20, learningRate=0.001, gamma=0.99, epsilon=1.0, epsilonDecay=0.995, epsilonMin=0.01, threshold=0.995**5, alpha=0.8):
        self.sCObj = simulationControls()
        self.dGObj = TLSDataGenerator()
        self.qTable = dict()
        self.NN = dict()
        self.optimizer = dict()
        self.memories = dict()
        self.trafficLight = ""
        self.batchSize = batchSize
        self.capacity = capacity
        self.learningRate = learningRate
        self.gamma = gamma
        self.alpha = alpha
        self.epsilon = epsilon
        self.epsilonDecay = epsilonDecay
        self.threshold = threshold
        self.currState = dict()
        self.nextState = dict()
        self.action = 0
        self.reward = 0
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.totalRewardEpochs = []
        self.totalRewardEpisodes = []
        self.cumulativeReward = dict()
        self.prevCriticPredicted = 0
        self.initialiseNN()

    def initialiseNN(self):
        for trafficLight in self.dGObj.trafficLights:
            self.NN[trafficLight] = neuralNetwork(len(self.dGObj.trafficLightsAndLanes[trafficLight]), len(self.dGObj.trafficLightsAndLanes[trafficLight])).to(self.device)
            self.optimizer[trafficLight] = optim.Adam(self.NN[trafficLight].parameters(), lr=self.learningRate)
            self.memories[trafficLight] = ReplayMemory(self.capacity)
            self.currState[trafficLight] = self.getCurrentState(trafficLight)
            self.cumulativeReward[trafficLight] = 0

    def getCurrentState(self, trafficLight):
        maxSpeed = []
        laneDensities = []
        laneLengths = []
        avgSpeeds = []
        lanes = self.dGObj.trafficLightsAndLanes[trafficLight]
        for lane in lanes:
            laneLength = traci.lane.getLength(lane)
            maxSpeed.append(traci.lane.getMaxSpeed(lane))
            laneDensities.append(traci.lane.getLastStepVehicleNumber(lane) / laneLength)
            laneLengths.append(laneLength)
            avgSpeeds.append(traci.lane.getLastStepMeanSpeed(lane))
        currentPhase = [self.dGObj.charToInt[char] for char in traci.trafficlight.getRedYellowGreenState(trafficLight)] # Get the current phase of the traffic signal
        while len(currentPhase) != len(lanes):
            if len(currentPhase) < len(lanes):
                currentPhase.append(3)
            else:
                currentPhase.pop()
        state = torch.tensor([maxSpeed, laneDensities, laneLengths, avgSpeeds, currentPhase], dtype=torch.float32, device=self.device) # Create a tensor containing the traffic state
        return state

    def getNextState(self):
        if self.sCObj.nextStep():
            for trafficLight in self.dGObj.trafficLights:
                self.nextState[trafficLight] = self.getCurrentState(trafficLight)
            return True
        else:
            return False

    def calculateRewards(self):
        rewards = dict()
        localParameters = dict()
        globalParameters = sum(traci.vehicle.getWaitingTime(vehicle)
        + traci.vehicle.getCO2Emission(vehicle)
        + traci.vehicle.getFuelConsumption(vehicle)  for vehicle in traci.vehicle.getIDList())
        + traci.vehicle.getIDCount() # Get the total wait time for all vehicles in the simulation
        for trafficLight in self.dGObj.trafficLights:
            localParameters[trafficLight] = torch.tensor([traci.lane.getWaitingTime(lane)
            + traci.lane.getCO2Emission(lane)
            + traci.lane.getFuelConsumption(lane)
            + traci.lane.getLastStepVehicleNumber(lane)
            for lane in self.dGObj.trafficLightsAndLanes[trafficLight]], dtype=torch.float32, device=self.device) # Get the total wait time for all vehicles in the intersection controlled by the traffic light
            reward = -1 * (self.alpha * torch.sum(localParameters[trafficLight]) + (1 - self.alpha) * globalParameters) # Calculate the reward based on the weighted combination of wait time and emissions
            rewards[trafficLight] = torch.tensor([[reward]], dtype=torch.float32, device=self.device)

        return rewards, localParameters

    def chooseAction(self, prediction, trafficLight):
        if self.epsilon > self.threshold:
            self.epsilon *= self.epsilonDecay
            return random.randint(0,len(self.dGObj.trafficLightsAndStates[trafficLight])-1)
        bestAction = []
        for phase in self.dGObj.trafficLightsAndStates[trafficLight]:
            while len(phase) != len(prediction.squeeze()):
                if len(phase) < len(prediction.squeeze()):
                    phase.append(3)
                else:
                    phase.pop()
            phaseTensor = torch.tensor([phase], dtype=torch.float32, device=self.device)
            # print(len(phase))
            # print(len(prediction.squeeze()))
            bestAction.append(torch.sum(torch.mul(prediction, phaseTensor)))
        return bestAction.index(max(bestAction))
        # return bestAction array and the element with the maximum value

    def setStepPhases(self, actorPredictions):
        actions = dict()
        for trafficLight in self.dGObj.trafficLights:
            actions[trafficLight] = self.chooseAction(actorPredictions[trafficLight], trafficLight)
            self.sCObj.updatePhase(trafficLight, actions[trafficLight])
        return actions

    def runNN(self):
        actorPredictions = dict()
        criticPredictions = dict()
        for trafficLight in self.dGObj.trafficLights:
            actorPredictions[trafficLight], criticPredictions[trafficLight] = self.NN[trafficLight](self.currState[trafficLight])
        return actorPredictions, criticPredictions

    def calculateCriticLoss(self, rewards, criticPredictions):
        loss = dict()
        for trafficLight in self.dGObj.trafficLights:
            loss[trafficLight] = self.NN[trafficLight].criticLoss(target=rewards[trafficLight], input=criticPredictions[trafficLight])
        return loss

    def calculateActorLoss(self, predictedValues, actualValues):
        loss = dict()
        for trafficLight in self.dGObj.trafficLights:
            loss[trafficLight] = self.NN[trafficLight].actorLoss(target=actualValues[trafficLight], input=predictedValues[trafficLight].squeeze())
        return loss

    def runOptimization(self, actorLoss, criticLoss):
        for trafficLight in self.dGObj.trafficLights:
            self.optimizer[trafficLight].zero_grad()
            loss = actorLoss[trafficLight] + criticLoss[trafficLight]
            loss.backward()
            self.optimizer[trafficLight].step()

    def instantiateFirstRunVariables(self):
        localParameters = dict()
        for trafficLight in self.dGObj.trafficLights:
            localParameters[trafficLight] = torch.tensor([traci.lane.getWaitingTime(lane) + traci.lane.getCO2Emission(lane) + traci.lane.getFuelConsumption(lane) for lane in self.dGObj.trafficLightsAndLanes[trafficLight]], dtype=torch.float32, device=self.device) # Get the total wait time for all vehicles in the intersection controlled by the traffic light
        return localParameters

    def logRewards(self, rewards):
        totalEpisodeReward = 0
        totalReward = 0
        for trafficLight in self.dGObj.trafficLights:
            self.cumulativeReward[trafficLight] += rewards[trafficLight].squeeze().data.cpu().numpy()
            totalEpisodeReward += rewards[trafficLight].squeeze().data.cpu().numpy()
        self.totalRewardEpisodes.append(totalEpisodeReward/100000)

# ---------------------------------------------------------------------------------------------------------------------------------------------------------------- #

class classicRuns:
    def __init__(self, roundRobin=0, randomChoice=0):
        self.sCObj = simulationControls()
        self.dGObj = TLSDataGenerator()
        self.currState = dict()
        self.nextState = dict()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.actionQueue = dict()
        self.totalRewardEpochs = []
        self.totalRewardEpisodes = []
        self.randomChoice = randomChoice
        self.roundRobin = roundRobin
        if self.randomChoice == self.roundRobin:
            print("Choose either Round Robin or Random Choice.")
            exit(0)

    def getCurrentState(self, trafficLight):
        maxSpeed = []
        laneDensities = []
        laneLengths = []
        avgSpeeds = []
        lanes = self.dGObj.trafficLightsAndLanes[trafficLight]
        for lane in lanes:
            laneLength = traci.lane.getLength(lane)
            maxSpeed.append(traci.lane.getMaxSpeed(lane))
            laneDensities.append(traci.lane.getLastStepVehicleNumber(lane) / laneLength)
            laneLengths.append(laneLength)
            avgSpeeds.append(traci.lane.getLastStepMeanSpeed(lane))
        currentPhase = [self.dGObj.charToInt[char] for char in traci.trafficlight.getRedYellowGreenState(trafficLight)] # Get the current phase of the traffic signal
        while len(currentPhase) != len(lanes):
            if len(currentPhase) < len(lanes):
                currentPhase.append(2) # append yellow phases when phase length < number of lanes
            else:
                currentPhase.pop()

        state = torch.tensor([maxSpeed, laneDensities, laneLengths, avgSpeeds, currentPhase], dtype=torch.float32, device=self.device) # Create a tensor containing the traffic state
        return state

    # def getCurrentState(self, trafficLight):
    #     maxSpeed = []
    #     laneDensities = []
    #     laneLengths = []
    #     avgSpeeds = []
    #     lanes = self.dGObj.trafficLightsAndLanes[trafficLight]
    #     for lane in lanes:
    #         laneLength = traci.lane.getLength(lane)
    #         maxSpeed.append(traci.lane.getMaxSpeed(lane))
    #         laneDensities.append(traci.lane.getLastStepVehicleNumber(lane) / laneLength)
    #         laneLengths.append(laneLength)
    #         avgSpeeds.append(traci.lane.getLastStepMeanSpeed(lane))
    #     currentPhase = [self.dGObj.charToInt[char] for char in traci.trafficlight.getRedYellowGreenState(trafficLight)] # Get the current phase of the traffic signal
    #     state = torch.tensor([maxSpeed, laneDensities, laneLengths, avgSpeeds, currentPhase], dtype=torch.float32, device=self.device) # Create a tensor containing the traffic state
    #     return state

    def getNextState(self):
        if self.sCObj.nextStep():
            for trafficLight in self.dGObj.trafficLights:
                self.nextState[trafficLight] = self.getCurrentState(trafficLight)
            return True
        else:
            return False

    def calculateRewards(self):
        rewards = dict()
        localParameters = dict()
        globalParameters = sum(traci.vehicle.getWaitingTime(vehicle)
        + traci.vehicle.getCO2Emission(vehicle)
        + traci.vehicle.getFuelConsumption(vehicle)  for vehicle in traci.vehicle.getIDList())
        + traci.vehicle.getIDCount() # Get the total wait time for all vehicles in the simulation
        alpha = 0.8
        for trafficLight in self.dGObj.trafficLights:
            localParameters[trafficLight] = torch.tensor([traci.lane.getWaitingTime(lane)
            + traci.lane.getCO2Emission(lane)
            + traci.lane.getFuelConsumption(lane)
            + traci.lane.getLastStepVehicleNumber(lane)
            for lane in self.dGObj.trafficLightsAndLanes[trafficLight]], dtype=torch.float32, device=self.device) # Get the total wait time for all vehicles in the intersection controlled by the traffic light
            reward = -1 * (alpha * torch.sum(localParameters[trafficLight]) + (1 - alpha) * globalParameters) # Calculate the reward based on the weighted combination of wait time and emissions
            rewards[trafficLight] = torch.tensor([[reward]], dtype=torch.float32, device=self.device)
        return rewards

    def chooseActionRandom(self, trafficLight):
        return random.randint(0,len(self.dGObj.trafficLightsAndStates[trafficLight])-1)

    def chooseActionRoundRobin(self, trafficLight):
        if trafficLight not in self.actionQueue:
            self.actionQueue[trafficLight] = 0
        else:
            self.actionQueue[trafficLight] = (self.actionQueue[trafficLight] + 1)%(len(self.dGObj.trafficLightsAndStates[trafficLight])-1)
        return self.actionQueue[trafficLight]

    def setStepPhases(self):
        for trafficLight in self.dGObj.trafficLights:
            if self.roundRobin:
                action = self.chooseActionRoundRobin(trafficLight)
            elif self.randomChoice:
                action = self.chooseActionRandom(trafficLight)
            self.sCObj.updatePhase(trafficLight, action)

    def logRewards(self, rewards):
        totalEpisodeReward = 0
        totalReward = 0
        for trafficLight in self.dGObj.trafficLights:
            totalEpisodeReward += rewards[trafficLight].squeeze().data.cpu().numpy()
        self.totalRewardEpisodes.append(totalEpisodeReward/1000000)


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------- #

def runWithAgent(epochsNum):
    epochs = epochsNum
    agent = actorCritic()
    while epochs:
        prevLocalParameters = agent.instantiateFirstRunVariables()
        nextStepValid = True
        while nextStepValid:
            actorPredictions, criticPredictions = agent.runNN()
            # if agent.sCObj.step % 30 == 0:
            actions = agent.setStepPhases(actorPredictions)
            nextStepValid = agent.getNextState()
            if nextStepValid:
                rewards, currentLocalParameters = agent.calculateRewards()
                criticLoss = agent.calculateCriticLoss(rewards, criticPredictions)
                actorLoss = agent.calculateActorLoss(actorPredictions, prevLocalParameters)
                agent.runOptimization(actorLoss, criticLoss)
                prevLocalParameters = currentLocalParameters
                agent.logRewards(rewards)
            # else:
            #     nextStepValid = agent.getNextState()
        # print(agent.totalRewardEpisodes)
        agent.totalRewardEpochs.append(sum(agent.totalRewardEpisodes))
        plt.plot(agent.totalRewardEpisodes)
        plt.ylabel('Episode Rewards /1000000')
        # plt.show()
        plt.savefig(f'graphs/graphEpisodeNN{agent.sCObj.args.config}{epochsNum-epochs+1}.pdf')
        print("Epoch ",epochs)
        epochs -= 1
        agent.sCObj.startSimulation()
        nextStepValid = True
        agent.totalRewardEpisodes = []
    plt.close()
    plt.plot(agent.totalRewardEpochs)
    plt.ylabel('Epoch Rewards /1000000')
    # plt.show()
    plt.savefig(f'graphs/graphEpochNN{agent.sCObj.args.config}.pdf')
    plt.close()
    agent.sCObj.endSimulation()
    for model in agent.NN:
        torch.save(agent.NN[model].state_dict(),f"./models/{model}.pth")

# ---------------------------------------------------------------------------------------------------------------------------------------------------------------- #

def randomRun(epochsNum):
    epochs = epochsNum
    agent = classicRuns(randomChoice=1)
    while epochs:
        nextStepValid = True
        while nextStepValid:
            agent.setStepPhases()
            nextStepValid = agent.getNextState()
            if nextStepValid:
                rewards = agent.calculateRewards()
                agent.logRewards(rewards)
        agent.totalRewardEpochs.append(sum(agent.totalRewardEpisodes))
        plt.plot(agent.totalRewardEpisodes)
        plt.ylabel('Episode Rewards')
        plt.savefig(f'graphs/graphEpisodeRand{agent.sCObj.args.config}{epochsNum-epochs}.pdf')
        print("Epoch ",epochs)
        epochs -= 1
        agent.sCObj.startSimulation()
        nextStepValid = True
        agent.totalRewardEpisodes = []
    plt.close()
    plt.plot(agent.totalRewardEpochs)
    plt.ylabel('Epoch Rewards')
    plt.savefig(f'graphs/graphEpochRand{agent.sCObj.args.config}.pdf')
    plt.close()
    agent.sCObj.endSimulation()

# ---------------------------------------------------------------------------------------------------------------------------------------------------------------- #

def standardRun(epochsNum):
    epochs = epochsNum
    agent = classicRuns(roundRobin=1)
    while epochs:
        nextStepValid = True
        while nextStepValid:
            agent.setStepPhases()
            nextStepValid = agent.getNextState()
            if nextStepValid:
                rewards = agent.calculateRewards()
                agent.logRewards(rewards)
        agent.totalRewardEpochs.append(sum(agent.totalRewardEpisodes))
        plt.plot(agent.totalRewardEpisodes)
        plt.ylabel('Episode Rewards')
        plt.savefig(f'graphs/graphEpisodeRR{agent.sCObj.args.config}{epochsNum-epochs}.pdf')
        print("Epoch ",epochs)
        epochs -= 1
        agent.sCObj.startSimulation()
        nextStepValid = True
        agent.totalRewardEpisodes = []
    plt.close()
    plt.plot(agent.totalRewardEpochs)
    plt.ylabel('Epoch Rewards')
    plt.savefig(f'graphs/graphEpochRR{agent.sCObj.args.config}.pdf')
    plt.close()
    agent.sCObj.endSimulation()

# ---------------------------------------------------------------------------------------------------------------------------------------------------------------- #

def main():
    # standardRun(100)
    # randomRun(100)
    runWithAgent(100) # maximum hundred is good enough

if __name__ == "__main__":
    main()
# ---------------------------------------------------------------------------------------------------------------------------------------------------------------- #
