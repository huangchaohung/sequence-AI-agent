from template import Agent
import random
import time
from Sequence.sequence_utils import EMPTY
from agents.t_087.sequence_model import COORDS
from agents.t_087.sequence_model import SequenceGameRule as GameRule
from copy import deepcopy
import numpy as np
import math

THINKTIME = 0.8
NUM_PLAYERS = 2


class myAgent(Agent):
    def __init__(self, _id):
        super().__init__(_id)
        self.game_rule = GameRule(NUM_PLAYERS)
        # debug_count：debug用，统计跑了多少轮
        self.debug_count = 0
        # 同样的状况下，就不必重复计算了。提高效率。
        self._chip_cache = {}

    # Generates actions from this state.
    def GetActions(self, state):
        return self.game_rule.getLegalActions(state, self.id)

    def DoAction(self, state, action):
        self.game_rule.generateSuccessor(state, action, self.id)

    # 这里的plr_state是agent的state??
    def CheckSeq(self, chips, plr_state, last_coords):
        return self.game_rule.checkSeq(chips, plr_state, last_coords)

    def evaluate_sequences(self, chips, plr_coords, colour, seq_colour):
        directions = [(1, 0), (0, 1), (1, 1), (1, -1)]
        visited = set()
        seq_count = 0
        max_line_length = 0

        corner_positions = {(0, 0), (0, 9), (9, 0), (9, 9)}
        my_positions = set(plr_coords) | corner_positions
        for r, c in my_positions:
            for dr, dc in directions:
                # 重写窗口遍历逻辑
                for offset in range(-4, 1):  # 窗口大小为5
                    window = []
                    friendly = 0
                    empty = 0
                    opponent = 0
                    for i in range(5):
                        nr = r + (offset + i) * dr
                        nc = c + (offset + i) * dc
                        if 0 <= nr < 10 and 0 <= nc < 10:
                            ch = chips[nr][nc]
                            window.append((nr, nc))
                            if ch in [colour, seq_colour]:
                                friendly += 1
                            elif ch == EMPTY:
                                empty += 1
                            else:
                                opponent += 1
                        else:
                            break
                    # window里不够5个, 就说明有越界的。
                    if len(window) < 5:
                        continue

                    if friendly == 5:
                        key = frozenset(window)
                        if key not in visited:
                            visited.add(key)
                            seq_count += 1
                            if seq_count == 2:
                                return 500  # 提前返回最大分

                    # 加入封死检查逻辑：只对不含敌方的窗口加分
                    if opponent == 0:
                        if friendly == 4 and empty == 1:
                            max_line_length = max(max_line_length, 4)
                        elif friendly == 3 and empty >= 1:
                            max_line_length = max(max_line_length, 3)
                    elif opponent == 1:
                        if friendly == 4 and empty == 1:
                            max_line_length = max(max_line_length, 4)
                        elif friendly == 3 and empty >= 1:
                            max_line_length = max(max_line_length, 3)

                        # 只要窗口边上有敌方棋子，那就说明没完全被封
                        edge_positions = [window[0], window[4]]
                        edge_has_opponent = any(
                            chips[r][c] not in {EMPTY, colour, seq_colour}
                            for (r, c) in edge_positions
                        )
                        if edge_has_opponent:
                            # 边上是敌人，中间没敌人。少给点分
                            if friendly == 4 and empty == 0:
                                max_line_length = max(max_line_length, 3)
                            elif friendly == 3 and empty == 1:
                                max_line_length = max(max_line_length, 2)
                        
                        

        # 原中心格子得分逻辑（未修改）
        score = 0
        center_coords = [(4, 4), (4, 5), (5, 4), (5, 5)]
        center_count = sum(1 for r, c in center_coords if chips[r][c] in [colour, seq_colour])

        if center_count == 4:
            score += 500
        elif center_count == 3:
            score += 90
        elif center_count == 2:
            score += 50

        if seq_count == 1:
            score += 120
        elif max_line_length == 4:
            score += 80
        elif max_line_length == 3:
            score += 40
        elif max_line_length == 2:
            score += 10

        return score

    """
    def evaluate_sequences(self, chips, plr_coords, colour, seq_colour):
        directions = [(1, 0), (0, 1), (1, 1), (1, -1)]
        visited = set()
        seq_count = 0
        max_line_length = 0

        corner_positions = {(0, 0), (0, 9), (9, 0), (9, 9)}
        my_positions = set(plr_coords) | corner_positions

        def is_blocked(nr, nc):
            return not (0 <= nr < 10 and 0 <= nc < 10 and chips[nr][nc] == EMPTY)

        for r, c in my_positions:
            for dr, dc in directions:
                sequence = []
                # seq_seq用来记录这条 5 sequence里,有几个格子是已经属于另一个已完成的sequence的
                seq_seq = 0
                # 虽然只探索了一个方向,但是由于遍历了棋盘上所有自己的棋子，因此不会漏任何sequence
                for i in range(5):
                    nr = r + i * dr
                    nc = c + i * dc
                    if 0 <= nr < 10 and 0 <= nc < 10:
                        ch = chips[nr][nc]
                        if ch in [colour, seq_colour]:
                            sequence.append((nr, nc))
                            if ch == seq_colour:
                                seq_seq += 1
                        else:  # 中间有一个不是自己的，整条线断了，break
                            break
                    else:  # 越界了，退出循环
                        break

                if len(sequence) == 5 and seq_seq <= 1:
                    # 不能直接往set里放list, 因为list是可变的(mutable)对象
                    # 而set的元素必须是不可变且可哈希(hashable)的对象, 因此要先fronzenset()
                    key = frozenset(sequence)
                    if key not in visited:
                        visited.add(key)
                        seq_count += 1
                        if seq_count == 2:
                            return 500

                # 记录最长连线 (不是 5个的sequence,例如连着的3个或者4个)
                for length in [4, 3]:
                    line = []
                    for i in range(length):
                        nr = r + i * dr
                        nc = c + i * dc
                        if 0 <= nr < 10 and 0 <= nc < 10:
                            ch = chips[nr][nc]
                            if ch in [colour, seq_colour]:
                                line.append((nr, nc))
                            else:
                                break
                        else:
                            break
                    if len(line) == length:
                        # 检查两端是否被堵死
                        # 注意这里length为3的时候逻辑有点问题，XMMMOX这种情况没算堵住。之后改一下。？？？
                        pre_r, pre_c = r - dr, c - dc
                        post_r, post_c = r + length * dr, c + length * dc
                        if not (is_blocked(pre_r, pre_c) and is_blocked(post_r, post_c)):
                            max_line_length = max(max_line_length, length)

        score = 0
        center_coords = [(4, 4), (4, 5), (5, 4), (5, 5)]
        center_count = sum(1 for r, c in center_coords if chips[r][c] in [colour, seq_colour])

        if center_count == 4:
            score += 500
        elif center_count == 3:
            score += 90
        elif center_count == 2:
            score += 50

        if seq_count == 1:
            score += 120
        elif max_line_length == 4:
            score += 50
        elif max_line_length == 3:
            score += 30
        return score
    """

    def SelectAction(self, actions, game_state):
        # self._chip_cache.clear()  # 清空旧缓存
        root = MCTSNode(deepcopy(game_state))
        start_time = time.time()
        # cnn：debug用，不依赖时间
        # cnn = 100
        # while cnn:
        while time.time() - start_time < THINKTIME:
            # cnn = cnn - 1
            # 如果轮次太少，那么从根节点开始的第一层也探索不完。怎么办？？？
            # 比如有一张双眼j，那么第一个action就有500多种。而0.8s内实验显示只能跑二三百轮。
            node = self.select_node(root)
            if self.is_terminal(node.state):
                # 如果已经2个sequence了，直接返回这个路线上的第一个动作
                while node.parent is not None and node.parent.parent is not None:
                    node = node.parent
                return node.action
            # 否则照常模拟
            pseudo_G = self.simulate(node.state)
            self.backpropagate(node, pseudo_G)
            self.debug_count += 1
        print(f"simulate debug_count: {self.debug_count}")
        if root.children:
            # 选择访问次数最多的子节点，应该改为访问最大的Q的action？？？，另外不要else random，这样不好。
            best = max(root.children, key=lambda c: c.q_value)
            return best.action
        else:
            print("In SelectAction(): timeout,  select a random action!")
            return random.choice(actions)

    def select_node(self, node):
        while not self.is_terminal(node.state):
            actions = self.GetActions(node.state)
            if not node.is_fully_expanded(actions):
                return self.expand_node(node, actions)
            else:
                if not node.children:
                    # 在Monte Carlo tree search中，我没有补draft区的牌。所以可能会无action可用。？？？是否需要改getSuccessor()？？？
                    print("In select_node(): Node is fully expanded but has no children. Skipping UCT.")
                    # 这里就直接返回node吗？？？不太好！！！
                    return node
                else:
                    node = node.UCT()
        print("In select_node(): reach terminal node.")
        # 如果遇到终点，就直接返回这个终止节点
        return node

    def expand_node(self, node, legal_actions):
        existing_actions = {child.action['type'] + child.action['play_card'] + str(child.action.get('coords')) + child.action['draft_card']for child in node.children}
        untried_actions = [a for a in legal_actions if a['type'] + a['play_card'] + str(a.get('coords')) + a['draft_card'] not in existing_actions]
        if not untried_actions:
            print("In expand_node(): expand_node called on a fully-expanded node!")
            return node
        # 在所有未尝试过的动作中，优先选评分最高的扩展
        best_action = max(untried_actions, key=lambda a: self.evaluate_action(a, node.state))
        next_state = deepcopy(node.state)
        self.DoAction(next_state, best_action)
        child = MCTSNode(next_state, parent=node, action=best_action)
        node.children.append(child)
        return child

    def simulate(self, state):
        current_state = deepcopy(state)
        total_reward = 0
        gamma = 0.80
        discount = 1.0
        for _ in range(3):  # 模拟最多走3步
            actions = self.GetActions(current_state)
            if not actions:
                break
            # 对每个action 评分，选择分数最高的动作
            scores = [self.evaluate_action(a, current_state) for a in actions]
            best_index = scores.index(max(scores))
            best_action = actions[best_index]
            r = scores[best_index]
            self.DoAction(current_state, best_action)
            total_reward += discount * r
            discount *= gamma
        pseudo_G = total_reward + discount * self.state_heuristic(current_state)
        return pseudo_G

    def backpropagate(self, node, pseudo_G):
        gamma=0.80
        while node is not None:
            node.visits += 1
            # 将 evaluate_action 暂时当成 reward 
            if node.parent is not None:
                r = self.evaluate_action(node.action, node.parent.state)
            else:
                r = 0  # 根节点没有 parent 和 action
            # 折扣更新 G: G ← r + γG
            pseudo_G = r + gamma * pseudo_G
            # Q(s,a) ← Q(s,a) + 1/N(s,a) * (G - Q(s,a))
            node.q_value += (pseudo_G - node.q_value) / node.visits
            node = node.parent

    # 等会改is_terminal和state_heuristic？？？？
    # 注意，CheckSeq()函数只检查last_coords是否构成了sequence，而非全盘有几个sequence！！！！！！
    def is_terminal(self, state):
        # ？？？用CheckSeq()就行了吗？？？还是用evaluate_sequences()？？？
        agent = state.agents[self.id]
        last_action = agent.last_action
        if not last_action or last_action['type'] != 'place':
            return False  # 如果没有下棋或者没放棋子，不可能形成序列
        last_coords = last_action['coords']
        board = state.board.chips
        # 用 CheckSeq 检查序列数量
        seq_info, _ = self.CheckSeq(board, agent, last_coords)
        if seq_info is None:
            return False
        return seq_info['num_seq'] >= 2

    def state_heuristic(self, state):
        board = state.board.chips
        agent_state = state.agents[self.id]
        # 当前我方棋子位置
        my_coords = state.board.plr_coords[agent_state.colour]
        score = self.evaluate_sequences(board, my_coords, agent_state.colour, agent_state.seq_colour)
        return score

    # 对每个action的打分，暂时将它视为reward
    # 等会改一下，如果连城4个的被堵死了，就不给这4个连的加分了！！！？？？
    # 还有，如果中间空着的5连，那也要加分
    def evaluate_action(self, action, game_state):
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
            # 第 1 条：死牌换掉，要改吗？如果在被占了的4连、中心、等有价值的地方，还换吗？？？
            if action['play_card']:
                score += 100
                # 最后，挑选draft中的不同的牌，得到不同的score
                score += self.switch_draft_score(action, game_state)
                return score  # 换死牌是好事. 等下要改return返回的东西

        elif action['type'] == 'place':
            # 第 2 条：抢占中心处
            center_coords = [(4, 4), (4, 5), (5, 4), (5, 5)]
            if action['type'] == 'place' and (r, c) in center_coords:
                if all(board[y][x] in [EMPTY, my_colour, my_seq_colour] for y, x in center_coords):
                    score += 70  # 四中心全空或为己方颜色，抢占
                elif sum(board[y][x] in [opp_colour, opp_seq_colour] for y, x in center_coords) >= 2:
                    score += 80  # 对面快控住中心了，强烈抢占
                else:
                    score += 50

            # 第 3 条：对连着的sequence的加分
            score += self.score_connected_chips_cached(board, r, c, my_colour, my_seq_colour)

            # 第 8 条：手中没有 remove 卡，对面快连5，就用 place 封堵
            # if not any(card in ['jh', 'js'] for card in agent_state.hand):
            if self.score_connected_chips_cached(board, r, c, opp_colour, opp_seq_colour) >= 70:
                score += 70  # 虽然不是 remove，但防堵可给较高分

            # 最后，挑选draft中的不同的牌，得到不同的score
            score += self.switch_draft_score(action, game_state)
            return score

        # 如果手里有remove了，就5连的牌。那remove这里加分？？？（在switch_draft_score()里是不是也要加上这个？？？）
        elif action['type'] == 'remove':
            # 如果remove了这里，自己就5连的地方。那remove这里的action加分
            if self.score_connected_chips_cached(board, r, c, my_colour, my_seq_colour) >= 100:
                score += 90
            # 第 7 条：拆对方4连
            if self.score_connected_chips_cached(board, r, c, opp_colour, opp_seq_colour) >= 70:
                score += 80  # remove掉对方快成功的sequence
            # 尽量remove掉对方在中心处的棋子
            center_coords = [(4, 4), (4, 5), (5, 4), (5, 5)]
            if (r, c) in center_coords:
                center_opps = [board[y][x] in [opp_colour, opp_seq_colour] for y, x in center_coords].count(True)
                center_mine = [board[y][x] in [my_colour, my_seq_colour] for y, x in center_coords].count(True)
                if center_opps >= 2 and center_mine == 0:
                    score += 80
                elif center_mine >= 2 and center_opps == 1:
                    score += 80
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
            score += 120

        # if action['draft_card'] in ['jd','jc']:
        #     score += self.evaluate_sequences()
        # if action['draft_card'] in ['jh', 'js']:
        #     pass

        # 将第6条和第九条放在一起写。不然所有分都加上不合理。
        if action['draft_card']:
            for rr, cc in COORDS[action['draft_card']]:
                # 第 6 条：选 draft 卡能增加己方连线潜力
                if board[rr][cc] == EMPTY:
                    score += self.score_connected_chips_cached(board, rr, cc, my_colour, my_seq_colour)
                # 第 9 条：draft_card 是对手连线中的关键牌
                if board[rr][cc] == EMPTY:
                    if self.score_connected_chips_cached(board, rr, cc, opp_colour, opp_seq_colour) >= 50:
                        score += 50  # draft_card 对手潜在威胁

        # 第10条: 如果draft是中心区的牌,且中心是空的or敌方快占据了中心
        # 中心区对应的卡牌
        center_cards = ['2h', '3h', '4h', '5h']
        center_coords = [(4, 4), (4, 5), (5, 4), (5, 5)]
        if action['draft_card'] in center_cards:
            if all(board[y][x] in [EMPTY, my_colour, my_seq_colour] for y, x in center_coords):
                score += 80  # 四中心全空，抢夺中心牌
            elif sum(board[y][x] in [opp_colour, opp_seq_colour] for y, x in center_coords) >= 2:
                score += 100  # 对面快控住中心了，抢夺中心牌
            else:
                score += 70
        return score

    # 把二维棋盘转成 tuple of tuples，使其可哈希
    def _board_to_hash(self, board):
        return tuple(tuple(row) for row in board)

    # 
    def score_connected_chips_cached(self, board, r, c, colour, seq_colour):
        board_key = self._board_to_hash(board)
        key = (board_key, r, c, colour, seq_colour)
        if key in self._chip_cache:
            return self._chip_cache[key]
        score = self.score_connected_chips(board, r, c, colour, seq_colour)
        self._chip_cache[key] = score
        return score

    # 在某位置place棋子后可能形成的最大连线评分
    def score_connected_chips(self, board, r, c, colour, seq_colour):
        score = 0
        directions = [(1, 0), (0, 1), (1, 1), (1, -1)]
        corner_positions = {(0, 0), (0, 9), (9, 0), (9, 9)}
        for dr, dc in directions:
            for offset in range(-4, 1):  # 滑动窗口长度为 5
                window = []
                for i in range(5):
                    nr = r + (offset + i) * dr
                    nc = c + (offset + i) * dc
                    if 0 <= nr < 10 and 0 <= nc < 10:
                        window.append((nr, nc))
                    else:
                        break
                if len(window) < 5:
                    continue  # 越界跳过
                friendly_count = 1
                seq_colour_count = 0
                empty_count = 0
                blocked = False
                for (nr, nc) in window:
                    if (nr, nc) in corner_positions:
                        friendly_count += 1
                    elif board[nr][nc] == colour:
                        friendly_count += 1
                    elif board[nr][nc] == seq_colour:
                        friendly_count += 1
                        seq_colour_count += 1
                    elif board[nr][nc] == EMPTY:  # 空位
                        empty_count += 1
                    else:
                        blocked = True  # 敌方棋子
                        break
                # 打分策略
                if blocked:
                    if friendly_count >= 3:
                        score += 10  # 被封但形状还可以用
                    continue  # 完全被封，跳过
                elif friendly_count + empty_count == 5:
                    # 满5格潜力，按当前情况加分
                    if friendly_count == 5 and seq_colour_count <= 1:
                        score += 100  # 实际已成连5
                    elif friendly_count == 4 and empty_count == 1 and seq_colour_count <= 1:
                        score += 70
                    elif friendly_count == 3 and empty_count == 2 and seq_colour_count <= 1:
                        score += 40
                    elif friendly_count == 2:
                        score += 10
                    else:
                        continue
        return score


# 蒙特卡洛树的node
class MCTSNode:
    def __init__(self, state, parent=None, action=None):
        self.state = state  # SequenceState
        self.parent = parent
        self.action = action  # 当前节点是 parent 采取 action 得到的
        self.children = []
        self.visits = 0
        self.q_value = 0.0

    def is_fully_expanded(self, legal_actions):
        if not legal_actions:
            print("In is_fully_expanded(): there is no legal actions for this state")
            return True
        # 限制最多扩展 20 个action
        if len(self.children) >= 10:
            return True
        existing_actions = {child.action['play_card'] + str(child.action['coords']) for child in self.children}
        return all(a['play_card'] + str(a['coords']) in existing_actions for a in legal_actions)

    def UCT(self, C_p=1.0):
        return max(
            self.children,
            key=lambda child: child.q_value + 2 * C_p * math.sqrt((2 * math.log(self.visits + 1)) / (child.visits + 1e-6))
        )
