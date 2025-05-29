# Monte-Carlo Tree Search (MCTS) Method (used in myTeam_MCTS.py)

# Table of Contents
- [Monte-Carlo Tree Search (MCTS) Method (used in myTeam\_MCTS.py)](#monte-carlo-tree-search-mcts-method-used-in-myteam_mctspy)
- [Table of Contents](#table-of-contents)
    - [Motivation](#motivation)
    - [Application](#application)
    - [Solved Challenges](#solved-challenges)
    - [Trade-offs](#trade-offs)
      - [*Advantages*](#advantages)
      - [*Disadvantages*](#disadvantages)
    - [Future improvements](#future-improvements)
 
### Motivation  
In my previous individual submission, I designed a heuristic function to score each possible action, then applied a top-k depth-limited DFS to recursively search future outcomes. To introduce some exploration and balance exploitation, I added a softmax-based multi-armed bandit mechanism. However, this approach offered only shallow exploration. Due to strict time constraints, the search depth had to be limited, which meant potentially valuable long-term actions could be overlooked. Moreover, since softmax still relies on the initial heuristic scores, it lacks a deeper understanding of long-term strategy.

To address this, I adopted the Monte Carlo Tree Search (MCTS) method to enhance the agent’s ability to explore. The same heuristic used previously for scoring actions is now used as the reward function for MCTS. I also redesigned a state evaluation function to estimate how close a given state is to winning; this serves as the Q-value at the end of each simulation. After many rounds of simulation, the agent becomes better at estimating the long-term value of actions. This allows strategies that initially seem suboptimal but offer high long-term returns to be discovered and exploited.

### Application  
- Reward Function Used: 
  
  I reused the action_evaluation() function from my earlier individual submission to assign scores to each action. These scores were then used as the reward signal in MCTS. Below are a few examples of the scoring rules:
  - Bonus for replacing a dead card in hand.
  - Bonus for drafting a Jack from the draft pool.
  - Bonus for placing a chip in one of the center positions.
  - Bonus for forming sequences of different lengths (e.g., 2/3/4-in-a-row).
  - Bonus for blocking opponent’s potential sequences.
  - ...

- Q-Value Function Used: 
  
  I implemented a new function called evaluate_sequence() to evaluate the board state. Some key rules include:
  - If the agent has formed two valid sequences or controls all four center positions, a large score is assigned (interpreted as a win).
  - If one sequence is completed, 100 points are awarded.
  - Partial sequences (e.g., 3 or 4 in a row) receive scaled scores.

- Simulation Strategy:
  
  In the simulation phase, the agent selects actions by scoring them with action_evaluation(), simulates up to 3 steps ahead, and then uses evaluate_sequence() on the final state to determine the Q-value.

- How many iteration you run: 
  
  The number of iterations is not constant. In early game, due to a large action space and slower evaluation, the agent runs about 200–400 iterations within the time limit. However, as the game progresses, the number of legal actions decreases, simulations become shorter (since terminal states are reached more easily), and the evaluation functions (action_evaluation() and evaluate_sequence()) also run faster. As a result, in the late game, the number of iterations can reach 2,000–5,000 based on our experiments.

- the depth of each simulation: The depth of my simulation is 3.

### Solved Challenges
1. Initially, I considered directly using the provided CheckSeq() function to evaluate the state as the Q-value. However, I found that this function only checks how many sequences are formed after placing a specific chip. Therefore, I implemented a custom evaluate_sequence() function to assess the overall board state more comprehensively.
   
2. At first, the agent often failed to select obviously good actions (e.g., ignoring a Jack in the draft pool). After careful debugging, I found the issue was caused by limited computation time—there wasn't enough time to expand all children of the root node in each turn. This was especially problematic when holding a two-eyed Jack, as a single state could generate over 500 possible actions, most of which were irrelevant. To address this, I introduced the following optimizations:
   - Among all untried actions, each is scored using the evaluation function, and the one with the highest score is prioritized for expansion.
   - Only the top 10–20 actions (based on heuristic score) are considered for expansion, rather than all possible actions.
  
3. Additionally, both my action_evaluation() and evaluate_sequence() functions require scanning the entire board to assess potential sequences (e.g., assigning high scores for forming four in a row). During simulations, I noticed that applying the same set of actions in different orders often leads to the same outcome. Therefore, I adopted a dynamic programming-like caching strategy to avoid redundant evaluations and improve computational efficiency.
   
4. In both the expansion and simulation phases, decisions are made solely based on the agent’s current hand and the available draft cards—ignoring the opponent’s actions and randomness. As a result, different action sequences may lead to similar board states and scores. However, this is unrealistic, as in practice the opponent will contest cards and board positions. To address this, I introduced a discount factor γ to encourage the agent to perform advantageous actions earlier.


### Trade-offs  
#### *Advantages*  
- MCTS does not require full tree traversal. Instead, it gradually narrows down to the most promising subtrees as the number of simulations increases—making it particularly suitable for environments like Sequence, where the action space is large.
- Its performance improves steadily with more computation time.
- Even if some actions appear suboptimal at first glance, MCTS can still discover and exploit them if they yield long-term rewards through repeated simulations.


#### *Disadvantages*

- Due to limited decision time per turn, the Q-function and reward function must remain lightweight. If they're too complex, the agent may run out of time or fail to run enough simulations for MCTS to be effective.
- Because card drafting involves randomness, one major advantage of MCTS — reusing subtree information in future turns — is difficult to realize in this setting.


### Future improvements  

1. Since the draft pool only contains five cards, simulations often terminate early when the pool is exhausted. A potential improvement is to rewrite core methods in sequence_model.py, such as getLegalActions() and generateSuccessor(), to simulate more realistic card draws.
2. The current use of deepcopy() is costly. A lightweight custom copy function can be implemented to clone only the necessary parts of the state, significantly reducing overhead and increasing the number of MCTS iterations possible within the 1-second time limit.
3. Run many self-play MCTS games to collect (state, action, reward) tuples and train a neural network to approximate the Q-function. This learned Q-function could then replace simulation-based rollout in MCTS, accelerating decision-making.
