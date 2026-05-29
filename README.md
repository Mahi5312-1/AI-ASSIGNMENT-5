AI ASSIGNMENT-5 README

This repository contains four AI-based implementations covering major concepts in:

Game Tree Search
Recommendation Systems
Knowledge Graphs
Bayesian Networks

All programs are written in Python and are mostly self-contained.

1. Tic-Tac-Toe Game Tree Search Algorithms
Overview

This module implements four classical AI search algorithms on a 3×3 Tic-Tac-Toe board:

Minimax
Alpha-Beta Pruning
Depth-Limited Heuristic Search
Monte Carlo Tree Search (MCTS)

‘+’ represents the maximizing player and ‘-’ represents the minimizing player.

Requirements
Python 3.8 or higher
Built-in libraries: math, random, time
How to Run

Run the Python file containing the Tic-Tac-Toe implementation.

Key Features
Optimal move selection
Performance comparison between algorithms
Pruning efficiency tracking
Heuristic evaluation
Simulation-based decision making (MCTS)
Includes 8 automated test cases
Learning Outcomes
Adversarial search techniques
Game tree exploration
Optimization using pruning
Deterministic vs probabilistic AI methods
2. AI Travel Planner (Multi-User)
Overview

This system generates personalized travel plans for multiple users based on preferences such as interests, budget, diet, and travel mode.

Requirements
Python 3.7 or higher
Built-in library: collections
How to Run

Run the Python file containing the travel planner implementation.

Key Features
Multi-user support
Place recommendation using interest, rating, and cost
Food suggestions with beverage pairing
Automatic itinerary generation
Cost estimation including hotel, transport, and food
Learning Outcomes
Recommendation systems
Rule-based decision making
Personalization logic in AI systems
3. Knowledge Graph (University Domain)
Overview

This module implements a Knowledge Graph using RDFLib. It models relationships between students, courses, and departments using triples.

Requirements
Python 3.8 or higher
External library: rdflib (must be installed)
How to Run

Run the Python file containing the knowledge graph implementation.

Key Features
Ontology/schema creation using RDF and OWL
Data population with entities and relationships
SPARQL queries for:
Average grades
High scoring courses
Course recommendation system
Graph statistics (total triples)
Learning Outcomes
RDF, OWL, and SPARQL fundamentals
Semantic Web concepts
Graph-based knowledge representation
4. Bayesian Network (Medical Diagnosis)
Overview

This module implements a Bayesian Network for medical diagnosis (Cancer prediction) using probabilistic inference.

Variables include Smoking, Pollution, Cancer, XRay, and Dyspnoea.

Requirements
Python 3.8 or higher
Built-in libraries: itertools, collections
How to Run

Run the Python file containing the Bayesian Network implementation.

Key Features
Joint probability computation
Conditional probability queries
MAP (Most Probable Explanation) inference
D-Separation for independence checking
Includes 8 test cases for validation
Learning Outcomes
Bayesian inference
Probabilistic reasoning
Graphical models and conditional independence
Summary
Project	Concept
Tic-Tac-Toe AI	Game Tree Search
Travel Planner	Recommendation System
Knowledge Graph	Semantic Web
Bayesian Network	Probabilistic AI
General Requirements
Python 3.8 or higher recommended
Works on Windows, Linux, and macOS
Minimal external dependencies (only rdflib for Knowledge Graph)
Final Note

This collection demonstrates core AI techniques ranging from search algorithms to knowledge representation and probabilistic reasoning.