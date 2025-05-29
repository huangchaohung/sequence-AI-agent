# Conclusions and Learnings

## Conclusions



On the Sequence game:
- Sequence is a game of imperfect information. Solving it requires balancing short-term tactics with long-term planning, and combining local moves with global strategy.


On the different methods:
- The BFS + heuristic approach is simple and fast for local decisions, but due to shallow depth and lack of learning, we only used it as a fallback or early-stage baseline.
- Q-learning, after incorporating feature design and reward shaping, learned more strategic and stable gameplay. With good feature and reward design, it handled complex game states well, and we chose it as our main submission.
- MCTS was able to discover some “sacrifice now, win later” strategies, but was time-consuming and unstable when simulation rounds were limited. Especially in the early game, it struggled to reach a useful number of iterations.

  Overall, Q-learning performed best, so we submitted it as the main model, while MCTS served as a secondary backup.


On feature, reward, and Q-function design:
  - The effectiveness of learning depended heavily on how well we designed the input features, reward function, and Q-function. Early versions of Q-learning didn’t work well due to sparse rewards and simple features. After we added features like sequence length, center control, and jack usage, performance improved significantly.
  - We also realized that manual feature and reward design is hard and error-prone, and it limits generalization. That’s where we saw the potential value of deep learning.



## Learning
What Sequence taught us: 
  - This project gave us a hands-on opportunity to build decision-making agents in a complex environment. It helped us better understand real-world challenges like limited time, uncertainty, and high-dimensional state spaces.



Choosing the right method depends on the task
  - There’s no one-size-fits-all algorithm. The choice should depend on task complexity, state space size, and whether generalization is needed. Also, methods often need to be adapted or modified to fit the specific problem before they can be applied effectively.


Why deep learning matters
  - We relied on hand-crafted features and rewards in this project, but that limits flexibility and reusability. In the future, deep reinforcement learning could help the model automatically learn useful representations from raw states, reducing manual work and improving generalization and strategy discovery.


