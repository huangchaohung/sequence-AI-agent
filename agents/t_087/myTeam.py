from template import Agent
import random, time
from Sequence.sequence_utils import EMPTY
from agents.t_087.sequence_model import COORDS
from agents.t_087.sequence_model import SequenceGameRule as GameRule
from copy import deepcopy
import numpy as np
import math

THINKTIME   = 0.8
NUM_PLAYERS = 2

# 连着9个算2个sequences, 中心4个全占了也算2个sequence，有交叉的两个5也算???
# 只要草稿池 draft 为空，游戏就立刻结束，没有进行重新洗牌的操作。？？？
# 红心jh和黑桃js是单眼j,可以remove. 方块jd和梅花jc是双眼j,可以放在任一处.
# python general_game_runner.py -g Sequence --half-scale -a agents.t_087.test,agents.t_087.myTeam -p
# git push origin --delete tag 1525395
# git push origin 1525395
# git log -1
# git ls-remote --tags origin

"""
action[]有四种: action['play_card'], action['draft_card'], action['type'], action['coords']
action['play_card'], card应该是选择 agent手里的 一张卡. 是字符串
action['draft_card'], draft应该是选择 桌面上draft区的 一张卡. 是字符串
action['type']有三种：'trade', 'place', 'remove'
好像还有除了place,remove,trade的动作??? 是不是deadcard不换,直接过?
action['coords']是个坐标(r,c) ？？？这个是从-4到4,还是从0到9 ? ? ?
如：
某一个action =
{
    'type': 'place',
    'play_card': '8h',       # 当前打出的卡牌(例如 8 of hearts)
    'draft_card': 'jc',      # 从 draft 区域选择的一张卡
    'coords': (4, 5)         # 要放置(或移除)棋子的坐标,(row, col)
}
"""
class myAgent(Agent):
    def __init__(self,_id):
        super().__init__(_id)
        self.game_rule = GameRule(NUM_PLAYERS)

    # Generates actions from this state.
    def GetActions(self, state):
        return self.game_rule.getLegalActions(state, self.id)
    
    # 我的DoAction()只要执行generateSuccessor()就行了, 不需要返回什么别的值
    # 另外，这里传进来的state被更新了！！！
    """
    直接调用generateSuccessor()函数推测未来 会报错: 'Deck' object has no attribute 'cards'
    这是因为原始的 generateSuccessor() 要执行抽牌逻辑这一步需要访问 当前剩余的牌堆(deck)。
    在调用时，你传入的 state 里 没有牌堆这个信息（通常因为它是隐藏的）；
    所以 抽牌函数没法执行，就直接报错了；
    它不是“随机给你一张牌”这么简单，而是需要从剩余的牌堆中抽一张合法的牌；
    如果 deck 是 None 或没传进去，就报错了。

    合理怀疑: 
    SelectAction里传进来的game_state只是agent对应的game_state, 因为不能把所有信息都提供给玩家.
    而不是sequence_model.py里的SequenceState, 这个应该是整个游戏的state.

    修改: 

    """
    def DoAction(self, state, action):
        self.game_rule.generateSuccessor(state, action, self.id)
    
    # game_state就是sequence_model.py里的SequenceState
    # actions就是当下game_state下所有合法的action的集合
    def SelectAction2(self,actions,game_state):
        best_score = float('-inf')
        best_action = None
        start_time = time.time()
        for action in actions:
            if time.time() - start_time > THINKTIME:  # 思考时间太长, 就中止, 随机返回一个action
                print("In selectAction2. Thinking too much time")
                break
            score = self.my_heuristic(action, game_state)
            if score > best_score:
                best_score = score
                best_action = action
        return best_action if best_action else random.choice(actions)
    
    def SelectAction3(self,actions,game_state):
        start_time = time.time()
        # 对每个动作打分
        actions_scores = []
        for action in actions:
            if time.time() - start_time > THINKTIME: 
                print("In selectAction3. Thinking too much time")
                break
            score = self.my_heuristic(action, game_state)  # 你自己的评分函数
            actions_scores.append(score)
        # 按概率随机选择动作(带探索)
        probs = self.softmax(actions_scores)
        selected_action = random.choices(actions, weights=probs, k=1)[0]
        return selected_action
    
    def SelectAction(self, actions, game_state):
        start_time = time.time()
        MAX_DEPTH = 2
        cumu_best_score = float('-inf')
        best_action = None

        timeout_action = self.SelectAction2(actions, game_state)
        for action in actions:
            if time.time() - start_time > THINKTIME:
                print("In selectAction. Thinking too much time")
                return timeout_action
            # 模拟未来MAX_DEPTH步，并获取累计分数
            score = self.simulate_future_dfs_sampled_k(action, game_state, max_depth=MAX_DEPTH, top_k=3)
            if score > cumu_best_score:
                cumu_best_score = score
                best_action = action
        return best_action
    
    def simulate_future(self, first_action, rootstate, depth):
        # 执行第一步动作
        simu_state = deepcopy(rootstate)
        self.DoAction(simu_state, first_action)
        total_score = self.my_heuristic(first_action, rootstate)

        # 接下来向前模拟 depth 步
        for _ in range(depth):
            actions = self.GetActions(simu_state)
            if not actions:
                break
            scores = [self.my_heuristic(a, simu_state) for a in actions]
            probs = self.softmax(scores)
            chosen_action = random.choices(actions, weights=probs, k=1)[0]

            self.DoAction(simu_state, chosen_action)
            total_score += self.my_heuristic(chosen_action, simu_state)

        return total_score
    
    def simulate_future_dfs_sampled_k(self, first_action, rootstate, max_depth, top_k):
        """
        用非递归 DFS 模拟 future 的行动路径。每一层按 softmax 概率采样 top_k 个动作扩展。
        参数：
            max_depth: 向前模拟的步数
            top_k: 对每一层softmax采样的动作数量
        返回：
            总得分(初始得分 + 模拟路径中最高得分)
        """
        # 执行 first_action
        simu_state = deepcopy(rootstate)
        self.DoAction(simu_state, first_action)
        init_score = self.my_heuristic(first_action, rootstate)

        # 栈中元素: (当前state, 当前累计得分, 当前深度)
        stack = [(simu_state, 0, 1)]  # depth=1 因为 first_action 已执行
        max_total_score = float('-inf')

        while stack:
            state, cumulative_score, depth = stack.pop()

            if depth > max_depth:
                continue

            actions = self.GetActions(state)
            if not actions:
                max_total_score = max(max_total_score, cumulative_score)
                continue

            scores = [self.my_heuristic(a, state) for a in actions]
            probs = self.softmax(scores)

            # softmax 概率下随机采样 top_k 个动作(不重复)
            non_zero_count = np.count_nonzero(probs)
            sample_size = min(top_k, len(actions), non_zero_count)
            sampled_indices = np.random.choice(
                len(actions),
                size=sample_size,
                replace=False,
                p=probs
            )

            for i in sampled_indices:
                action = actions[i]
                next_state = deepcopy(state)
                self.DoAction(next_state, action)
                score = self.my_heuristic(action, next_state)
                total = cumulative_score + score
                stack.append((next_state, total, depth + 1))
                max_total_score = max(max_total_score, total)

        return init_score + max_total_score
    
    
    # 使用 softmax 概率分布
    def softmax(self, actions_scores):
        temperature = 0.1
        
        mean = np.mean(actions_scores)
        std = np.std(actions_scores) + 1e-8  # 防止除以0
        z_scores = [(s - mean) / std for s in actions_scores]
        exp_scores = [math.exp(s) for s in z_scores]

        # # 所有score都减去max_score,防止数值溢出
        # max_score = max(actions_scores)
        # # 计算出的指数值放在exp_scores[]里面
        # exp_scores = [math.exp( (s - max_score) / temperature) for s in actions_scores]

        total = sum(exp_scores)
        # 最终的每个action对应的softmax的概率分布
        probs = [e / total for e in exp_scores]
        return probs

    # 启发式打分函数
    def my_heuristic(self, action, game_state):
        score = 0
        board = game_state.board.chips
        agent_state = game_state.agents[self.id]
        my_colour = agent_state.colour
        my_seq_colour = agent_state.seq_colour
        opp_colour = agent_state.opp_colour
        opp_seq_colour = agent_state.opp_seq_colour
        r, c = action['coords'] if action['coords'] else (-1, -1)

        # action一共只有三种type
        if action['type'] == 'trade':
            # 第 1 条：死牌换掉
            if action['play_card']:
                score += 200
                # 最后，挑选draft中的不同的牌，得到不同的score
                score += self.switch_draft_score(action, game_state)
                return score  # 换死牌是好事. 等下要改return返回的东西
            
        elif action['type'] == 'place':
            # 第 2 条：抢占中心处
            center_coords = [(4, 4), (4, 5), (5, 4), (5, 5)]
            if action['type'] == 'place' and (r, c) in center_coords:
                chips = [board[y][x] for y, x in center_coords]
                if all(board[y][x] == EMPTY for y, x in center_coords):
                    score += 60  # 四中心全空，抢占
                elif sum(board[y][x] == opp_colour for y, x in center_coords) >= 2:
                    score += 80  # 对面快控住中心了，强烈抢占
                else:
                    score += 40
            
            # 第 3 条：对连着的sequence的加分
            score += self.score_connected_chips(board, r, c, my_colour)
            
            # 第 8 条：手中没有 remove 卡，对面快连5，就用 place 封堵
            if not any(card in ['jh', 'js'] for card in agent_state.hand):
                if self.detect_opponent_four_line(board, r, c, opp_colour):
                    score += 40  # 虽然不是 remove，但防堵可给较高分

            # 最后，挑选draft中的不同的牌，得到不同的score
            score += self.switch_draft_score(action, game_state)
            return score

        elif action['type'] == 'remove':
            # 第 7 条：拆对方4连
            if self.detect_opponent_four_line(board, r, c, opp_colour):
                score += 50  # remove掉对方快成功的sequence
            # 尽量remove掉对方在中心处的棋子
            center_coords = [(4, 4), (4, 5), (5, 4), (5, 5)]
            if (r, c) in center_coords:
                center_opps = [board[y][x] == opp_colour for y, x in center_coords].count(True)
                center_mine = [board[y][x] == my_colour for y, x in center_coords].count(True)
                if center_opps >= 2 and center_mine == 0:
                    score += 70
                else:
                    score += 40
            # 最后，挑选draft中的不同的牌，得到不同的score
            score += self.switch_draft_score(action, game_state)
            return score
        
        # 还有除了place,remove,trade的动作??? 是不是deadcard不换，直接过?
        print("action type not in [place,remove,trade]. ?????")
        return 0

    # 选择一张draft区的牌. 每个action都要用到,所以单独抽象出来
    def switch_draft_score(self, action, game_state):
        score = 0
        board = game_state.board.chips
        agent_state = game_state.agents[self.id]
        my_colour = agent_state.colour
        my_seq_colour = agent_state.seq_colour
        opp_colour = agent_state.opp_colour
        opp_seq_colour = agent_state.opp_seq_colour
        
        # 第 5 条：如果要draft的卡是j, 那就加分
        if action['draft_card'] in ['jd', 'jc', 'jh', 'js']:
            score += 30
        
        # 第 6 条：选 draft 卡能增加己方连线潜力
        if action['draft_card']:
            for rr, cc in COORDS[action['draft_card']]:
                if board[rr][cc] == EMPTY:
                    score += self.score_connected_chips(board, rr, cc, my_colour) // 2
        
        # 第 9 条：draft_card 是对手连线中的关键牌
        if action['draft_card'] and action['draft_card'][0] != 'j':
            for rr, cc in COORDS[action['draft_card']]:
                if board[rr][cc] == EMPTY:
                    if self.score_connected_chips(board, rr, cc, opp_colour) >= 40:
                        score += 20  # draft_card 对手潜在威胁
        
        # 第10条: 如果draft是中心区的牌,且中心是空的or敌方快占据了中心
        # 中心区对应的卡牌
        center_cards = ['2h','3h','4h','5h']
        center_coords = [(4, 4), (4, 5), (5, 4), (5, 5)]
        if action['draft_card'] in center_cards:
            if all(board[y][x] == EMPTY for y, x in center_coords):
                    score += 60  # 四中心全空，抢夺中心牌
            elif sum(board[y][x] == opp_colour for y, x in center_coords) >= 2:
                    score += 70  # 对面快控住中心了，抢夺中心牌
            else:
                score += 40
        
        return score

    # 在某位置place棋子后可能形成的最大连线评分 
    def score_connected_chips(self, board, r, c, colour):
        score = 0
        directions = [(1,0),(0,1),(1,1),(1,-1)] # 水平，垂直，右斜，左斜
        corner_positions = {(0, 0), (0, 9), (9, 0), (9, 9)}
        for dr, dc in directions:
            count = 1  # 现在要下的这一颗
            for posi_or_nega in [1, -1]:
                for i in range(1, 5):
                    nr, nc = r + posi_or_nega * i * dr, c + posi_or_nega * i * dc
                    if 0 <= nr < 10 and 0 <= nc < 10:
                        if board[nr][nc] == colour or (nr, nc) in corner_positions:
                            count += 1
                        else:
                            break
                    else:
                        break
            if count == 5:
                score += 100
            elif count == 4:
                score += 40
            elif count == 3:
                score += 20
            elif count == 2:
                score += 10
        return score

    # 判断某点是否处在敌方四连附近，用于封堵
    def detect_opponent_four_line(self, board, r, c, opp_colour):
        directions = [(1,0),(0,1),(1,1),(1,-1)] # 水平，垂直，右斜，左斜
        corner_positions = {(0, 0), (0, 9), (9, 0), (9, 9)}
        for dr, dc in directions:
            count = 1
            for posi_or_nega in [1, -1]:
                for i in range(1, 4):
                    nr, nc = r + posi_or_nega * i * dr, c + posi_or_nega * i * dc
                    if 0 <= nr < 10 and 0 <= nc < 10:
                        if board[nr][nc] == opp_colour or (nr, nc) in corner_positions:
                            count += 1
                        else:
                            break
                    else:
                        break
            if count == 4:
                return True
        return False

