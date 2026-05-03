# Sequence AI Agent (COMP90054 AI Planning for Autonomy)

An autonomous game-playing agent built for the University of Melbourne COMP90054 Sequence competition. This project explored how artificial intelligence techniques such as Q-learning, Monte Carlo Tree Search (MCTS), and heuristic search strategies can be combined to compete effectively in the board game Sequence.

Designed and developed by Team 87.

--------------------------------------------------

## Project Overview

The objective of this assignment was to design an AI agent that can play the game Sequence, a competitive strategy board game involving:

- hidden information (cards in hand)
- tactical placement of chips
- blocking opponents
- creating sequences of five
- adapting under uncertainty

The challenge was not only to build a functional agent, but to apply multiple AI techniques and optimise real match performance.

--------------------------------------------------

## AI Techniques Used

1. Q-Learning Agent (with BFS Fallback)

A reinforcement learning agent that learns action values using linear function approximation and reward shaping.

2. Monte Carlo Tree Search (MCTS)

A planning-based agent using forward simulation with top-action expansion and state caching.

--------------------------------------------------

## Handcrafted Strategic Knowledge

- Centre Control
- Prioritising Jacks
- Extending Sequences
- Tactical Blocking
- Draft Optimisation

--------------------------------------------------

## Experimental Results

Q-Learning:
- vs Random: 50/0/0
- vs First Move: 50/0/0
- vs 2-step BFS: 42/0/8

MCTS:
- vs Random: 50/0/0
- vs First Move: 50/0/0
- vs 2-step BFS: 34/1/15

Head-to-head:
- Q-learning wins: 32
- MCTS wins: 18

--------------------------------------------------

## Technical Skills Demonstrated

- Reinforcement Learning
- Monte Carlo Tree Search
- Heuristic Search
- Feature Engineering
- Reward Shaping
- Python
- Performance Benchmarking

--------------------------------------------------

## Author

Chao Hung Huang
NUS Master of Data Science and Machine Learning Student
