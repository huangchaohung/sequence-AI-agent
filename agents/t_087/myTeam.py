import time, random
from Sequence.sequence_model import SequenceGameRule as GameRule
from Sequence.sequence_model import COORDS
from Sequence.sequence_utils import *
from copy import deepcopy
from collections import deque
import json
import os
import math

 
THINKTIME   = 0.05
NUM_PLAYERS = 2

class myAgent():
    def __init__(self, _id, alpha=0.1, gamma=0.9, epsilon=0.1):
        self.id = _id
        self.game_rule = GameRule(NUM_PLAYERS)
        self.alpha = alpha      # Learning rate
        self.gamma = gamma      # Discount factor
        self.epsilon = epsilon  # Exploration rate
        self.weights = {}
        self.load_weights()

    # to evaluate Q-value 
    def compute_q_value(self, features):
        return sum(self.weights.get(k, 0.0) * v for k, v in features.items())

    def normalize_weights(self):
        norm = math.sqrt(sum(w ** 2 for w in self.weights.values()))
        if norm > 0:
            for key in self.weights:
                self.weights[key] /= norm

    # for reward shaping
    def shaped_reward(self, features):
        reward = 0.0

        reward += 0.005 * features.get('draft_card_potential', 0)

        reward += 0.001 * features.get('sequence_2', 0)
        reward += 0.01 * features.get('sequence_3', 0)
        reward += 0.07 * features.get('sequence_4', 0)
        reward += 0.2 * features.get('sequence_complete', 0)

        reward += 0.0001 * features.get('placed_in_corner', 0)

        reward += 0.2 * features.get('jack_place_sequence_complete', 0)

        reward -= 0.001 # step penalty for non-meanful actions
        
        return reward

    def reward_and_features(self, state, action):
        features = {}

        chips = state.board.chips

        corner_positions = {(0, 1), (1, 0), (1, 1), (0, 8), (1, 9), (1, 8),
                            (8, 0), (9, 1), (8, 1), (8, 9), (9, 8), (8, 8)}

        # Draft card potential
        draft_card = action.get('draft_card')
        features['draft_card_potential'] = 1 if self.evaluate_draft_card_potential(state, self.id, draft_card) else 0

        # sequence features
        if action['type'] == 'place':
            x, y = action['coords']
            _, _, seq_found = self.checkSeq(chips, state.agents[self.id], (x, y))
            
            card = action['play_card']
            if card in ['js', 'jd', 'jh', 'jc']: # additional reward for using Jack to form a sequence
                features['jack_place_sequence_complete'] = 1 if (seq_found.get('vr',0) or
                                                      seq_found.get('hz',0) or
                                                      seq_found.get('d1',0) or
                                                      seq_found.get('d2',0) or
                                                      seq_found.get('hb',0)) else 0
                
            features['sequence_2'] = 1 if seq_found.get('2',0) else 0
            #print("seq 2 found ", seq_found.get('2',0))
            features['sequence_3'] = 1 if seq_found.get('3',0) else 0
            #print("seq 3 found ", seq_found.get('3',0))
            features['sequence_4'] = 1 if seq_found.get('4',0) else 0
            #print("seq 4 found ", seq_found.get('4',0))
            features['sequence_complete'] = 1 if (seq_found.get('vr',0) or
                                                  seq_found.get('hz',0) or
                                                  seq_found.get('d1',0) or
                                                  seq_found.get('d2',0) or
                                                  seq_found.get('hb',0)) else 0
            #print("seq 5 found ", seq_found.get('sequence_complete',0))

            # Position-based features
            features['placed_in_corner'] = int((x, y) in corner_positions)
 
        # Compute reward
        reward = self.shaped_reward(features)
        #print(f"Reward: {reward}")
        return reward, features
    
    def SelectAction(self, actions, rootstate):
        EPSILON = 0.5
        best_q = -float('inf')
        best_action = None
        start_time = time.time()

        # hard-coded fighting over the centre space
        center_positions = [(4, 4), (4, 5), (5, 4), (5, 5)]
        
        for act in actions:
            if time.time() - start_time > THINKTIME:
                return random.choice(actions)
            if act['type'] == 'remove' and act['coords'] in center_positions and (act['draft_card'] in ['js', 'jh', 'jd', 'jc'] or act['draft_card'] in ['2h', '3h', '4h', '5h']):
                return act
            elif act['type'] == 'place' and act['coords'] in center_positions and (act['draft_card'] in ['js', 'jh', 'jd', 'jc'] or act['draft_card'] in ['2h', '3h', '4h', '5h']):
                return act
        for act in actions:
            if time.time() - start_time > THINKTIME:
                return random.choice(actions)
            if act['type'] == 'remove' and act['coords'] in center_positions:
                return act
            elif act['draft_card'] in ['js', 'jh', 'jd', 'jc']:
                return act
            elif act['draft_card'] in ['2h', '3h', '4h', '5h']:
                return act
            elif act['type'] == 'place' and act['coords'] in center_positions:
                return act
                
        # else use q-function to find the best action
        for action in actions:
            if time.time() - start_time > THINKTIME:
                return random.choice(actions)

            _, features = self.reward_and_features(rootstate, action)

            q_value = self.compute_q_value(features)

            if abs(q_value) < EPSILON:  # for unseen cases, use BFS instead
                continue
            elif q_value > best_q:
                best_q = q_value
                best_action = action

        if best_action is not None:
            # Simulate the action
            next_state = deepcopy(rootstate)
            next_state = self.generateSuccessor(next_state, best_action, self.id)

            # Get reward
            reward, _ = self.reward_and_features(rootstate, best_action)

            # Learn from the experience
            self.learn(rootstate, best_action, next_state, reward)
            self.normalize_weights()
            self.save_weights()
            return best_action

        # BFS fallback for unseen states
        MAX_DEPTH = 2
        queue = deque([(deepcopy(rootstate), [], 0, 0)])
        best_path = []
        max_reward = -float('inf')

        while queue and time.time() - start_time < THINKTIME:
            state, path, reward_so_far, depth = queue.popleft()
            if depth >= MAX_DEPTH:
                continue

            new_actions = self.game_rule.getLegalActions(state, self.id)
            for a in new_actions:
                next_state = deepcopy(state)
                next_state = self.generateSuccessor(next_state, a, self.id)
                plr_score = next_state.agents[self.id].score
                current_reward = plr_score - rootstate.agents[self.id].score

                draft_card = a.get('draft_card')
                draft_bonus = self.evaluate_draft_card_potential(state, self.id, draft_card)

                new_total_reward = reward_so_far + current_reward + 0.8 * draft_bonus
                new_path = path + [a]

                if new_total_reward > max_reward:
                    max_reward = new_total_reward
                    best_path = new_path

                new_depth = depth + 1
                queue.append((next_state, new_path, new_total_reward, new_depth))

        if best_path:
            best_bfs_action = best_path[0]
            next_state = deepcopy(rootstate)
            next_state = self.generateSuccessor(next_state, best_bfs_action, self.id)
            reward, _ = self.reward_and_features(rootstate, best_bfs_action)

            self.learn(rootstate, best_bfs_action, next_state, reward)
            self.normalize_weights()
            self.save_weights()
            return best_bfs_action

        # Fallback of last resort — return a random valid action
        fallback_action = random.choice(actions)
        next_state = deepcopy(rootstate)
        next_state = self.generateSuccessor(next_state, fallback_action, self.id)
        reward, _ = self.reward_and_features(rootstate, fallback_action)

        self.learn(rootstate, fallback_action, next_state, reward)
        self.normalize_weights()
        self.save_weights()
        return fallback_action



    def learn(self, state, action, next_state, reward):
        _, features = self.reward_and_features(state, action)

        # Compute Q(s, a)
        current_q = self.compute_q_value(features)

        # Estimate max Q(s', a') for next state
        next_actions = self.game_rule.getLegalActions(next_state, self.id)
        if next_actions:
            next_qs = []
            for next_action in next_actions:
                _, next_features = self.reward_and_features(next_state, next_action)
                next_qs.append(self.compute_q_value(next_features))
            max_next_q = max(next_qs)
        else:
            max_next_q = 0.0

        # Q-learning update
        target = reward + self.gamma * max_next_q
        td_error = target - current_q
        td_error = max(min(td_error, 100), -100)

        for k in features:
            self.weights[k] += self.alpha * td_error * features[k]
        
        #print(f"Learning update:")
        #print(f"  Features: {features}")
        #print(f"  Q(s,a): {current_q:.4f}, Target: {target:.4f}, TD error: {td_error:.4f}")
        #print(f"  Updated weights: {self.weights}")


        
    # a modified version of generateSuccessor to omit drawing from the deck and only focus on using the cards in hand   
    def generateSuccessor(self, state, action, agent_id):
        state.board.new_seq = False
        plr_state = state.agents[agent_id]
        plr_state.last_action = action 
        reward = 0
                
        card  = action['play_card']
        draft = action['draft_card']
        if card:
            plr_state.hand.remove(card)                 
            plr_state.discard = card                    
            state.deck.discards.append(card)            
            state.board.draft.remove(draft)             
            plr_state.hand.append(draft)                
        
        if action['type']=='trade':
            plr_state.trade = True 
            plr_state.agent_trace.action_reward.append((action,reward)) 
            return state

        r,c = action['coords']
        if action['type']=='place':
            state.board.chips[r][c] = plr_state.colour
            state.board.empty_coords.remove(action['coords'])
            state.board.plr_coords[plr_state.colour].append(action['coords'])
        elif action['type']=='remove':
            state.board.chips[r][c] = EMPTY
            state.board.empty_coords.append(action['coords'])
            state.board.plr_coords[plr_state.opp_colour].remove(action['coords'])
        
        if action['type']=='place':
            reward += self.card_positioning(state, agent_id, (r,c))
            seq,seq_type,seq_found = self.checkSeq(state.board.chips, plr_state, (r,c))
            if seq:
                #print("reward from sequence is ", 3 * seq_found['2'] + 10 * seq_found['3'] + 30 * seq_found['4'] + 50 * (seq_found['vr']+ seq_found['hz']+seq_found['d1']+seq_found['d2']+seq_found['hb']))
                reward += 3 * seq_found['2'] + 10 * seq_found['3'] + 30 * seq_found['4'] + 200 * (seq_found['vr']+ seq_found['hz']+seq_found['d1']+seq_found['d2']+seq_found['hb'])
                state.board.new_seq = seq_type
                for sequence in seq['coords']:
                    for r,c in sequence:
                        if state.board.chips[r][c] != JOKER: 
                            state.board.chips[r][c] = plr_state.seq_colour
                            try:
                                state.board.plr_coords[plr_state.colour].remove(action['coords'])
                            except: 
                                pass
                plr_state.completed_seqs += seq['num_seq']
                plr_state.seq_orientations.extend(seq['orientation'])
        
        #print("reward from positions is ", self.card_positioning(state, agent_id))
        
        plr_state.trade = False 
        plr_state.agent_trace.action_reward.append((action,reward)) 
        plr_state.score += reward
        return state
    
    # heuristic for BFS
    def card_positioning(self, state, agent_id, last_coordinates):
        #print(last_coordinates)
        score = 0
        lr,lc = last_coordinates
        center_positions = [(4, 4), (4, 5), (5, 4), (5, 5)]  # Coordinates for the 4 center positions
        
        plr_state = state.agents[agent_id]
        
        # Check if the agent controls all center positions, if yes, they win
        center_control = sum(1 for r, c in center_positions if state.board.chips[r][c] == plr_state.colour)
        if center_control == 4:  # Agent has all 4 center positions
            return 1000
        
        # Reward for placing in the corner
        corner_positions = [(0, 1), (1, 0), (1, 1), (0, 8), (1, 9), (1, 8),
                            (8, 0), (9, 1), (8, 1), (8, 9), (9, 8), (8, 8)]  # The 4 corners

        for r, c in center_positions: 
            if lr == r and lc == c:
                score += 100
            
        for r, c in corner_positions: 
            if lr == r and lc == c:
                score += 10

        patterns = [
            [(-4,0),(-3,0),(-2,0),(-1,0),(0,0),(1,0),(2,0),(3,0),(4,0)],  # vertical
            [(0,-4),(0,-3),(0,-2),(0,-1),(0,0),(0,1),(0,2),(0,3),(0,4)],  # horizontal
            [(-4,-4),(-3,-3),(-2,-2),(-1,-1),(0,0),(1,1),(2,2),(3,3),(4,4)],  # diagonal
            [(-4,4),(-3,3),(-2,2),(-1,1),(0,0),(1,-1),(2,-2),(3,-3),(4,-4)]   # diagonal
        ]
        
        
        opp_colour = state.agents[agent_id].opp_colour
        
        
        for pattern in patterns:
            line = [(lr + dr, lc + dc) for dr, dc in pattern]
            line = [p for p in line if 0 <= p[0] < 10 and 0 <= p[1] < 10]
            opp_line = [state.board.chips[r][c] for r, c in line]
            
            # Count sequences for opponent
            seq_len = 0
            for ch in opp_line:
                if ch == opp_colour:
                    seq_len += 1
                else:
                    if seq_len >= 2:
                        score += seq_len * 7
                    seq_len = 0
            if seq_len >= 2:
                score += seq_len * 7

        return score

    # modified checkSeq from the gamerule file to custom check sequences of 2, 3, 4, or 5
    def checkSeq(self, chips, plr_state, last_coords):
        clr, sclr = plr_state.colour, plr_state.seq_colour
        oc, os = plr_state.opp_colour, plr_state.opp_seq_colour
        seq_type = TRADSEQ
        seq_coords = []
        seq_found = {'vr':0, 'hz':0, 'd1':0, 'd2':0, 'hb':0, '2':0, '3':0, '4':0}
        found = False
        nine_chip = lambda x, clr: len(x) == 9 and len(set(x)) == 1 and clr in x
        lr, lc = last_coords

        # All joker spaces become player chips for the purposes of sequence checking.
        for r, c in COORDS['jk']:
            chips[r][c] = clr

        # Check "heart of the board" - if controlled by one team, game is over.
        coord_list = [(4,4), (4,5), (5,4), (5,5)]
        heart_chips = [chips[y][x] for x,y in coord_list]
        if EMPTY not in heart_chips and (clr in heart_chips or sclr in heart_chips) and not (oc in heart_chips or os in heart_chips):
            seq_type = HOTBSEQ
            seq_found['hb'] += 2
            seq_coords.append(coord_list)

        # Directions: vertical, horizontal, and two diagonals.
        vr = [(-4,0), (-3,0), (-2,0), (-1,0), (0,0), (1,0), (2,0), (3,0), (4,0)]
        hz = [(0,-4), (0,-3), (0,-2), (0,-1), (0,0), (0,1), (0,2), (0,3), (0,4)]
        d1 = [(-4,-4), (-3,-3), (-2,-2), (-1,-1), (0,0), (1,1), (2,2), (3,3), (4,4)]
        d2 = [(-4,4), (-3,3), (-2,2), (-1,1), (0,0), (1,-1), (2,-2), (3,-3), (4,-4)]

        for seq, seq_name in [(vr, 'vr'), (hz, 'hz'), (d1, 'd1'), (d2, 'd2')]:
            coord_list = [(r+lr, c+lc) for r,c in seq]
            coord_list = [i for i in coord_list if 0 <= min(i) and 9 >= max(i)]  # Keep coords inside board
            chip_line = ''.join([chips[r][c] for r,c in coord_list])

            # Check if there exists 9 identical chips in a row (counts as 2 sequences).
            if nine_chip(chip_line, clr):
                seq_found[seq_name] += 2
                seq_coords.append(coord_list)

            # If no seq_colour in line, do partial run detection:
            if sclr not in chip_line:
                sequence_len = 0
                start_idx = 0
                for i in range(len(chip_line)):
                    if chip_line[i] == clr:
                        sequence_len += 1
                    else:
                        if sequence_len >= 5:
                            seq_found[seq_name] += 1
                            seq_coords.append(coord_list[start_idx:start_idx+5])
                            break
                        elif sequence_len == 4:
                            seq_found['4'] += 1
                            seq_coords.append(coord_list[start_idx:start_idx+4])
                            break
                        elif sequence_len == 3:
                            seq_found['3'] += 1
                            seq_coords.append(coord_list[start_idx:start_idx+3])
                            break
                        elif sequence_len == 2:
                            seq_found['2'] += 1
                            seq_coords.append(coord_list[start_idx:start_idx+2])
                            break
                        start_idx = i + 1
                        sequence_len = 0
                # Edge case: check if last run goes to end of line
                if sequence_len >= 5:
                    seq_found[seq_name] += 1
                    seq_coords.append(coord_list[start_idx:start_idx+5])
                elif sequence_len == 4:
                    seq_found['4'] += 1
                    seq_coords.append(coord_list[start_idx:start_idx+4])
                elif sequence_len == 3:
                    seq_found['3'] += 1
                    seq_coords.append(coord_list[start_idx:start_idx+3])
                elif sequence_len == 2:
                    seq_found['2'] += 1
                    seq_coords.append(coord_list[start_idx:start_idx+2])

            else:
                # Check for sequences of length 5 with at most 1 seq_colour chip allowed
                patterns = [clr*5, clr*4+sclr, clr*3+sclr+clr, clr*2+sclr+clr*2, clr+sclr+clr*3, sclr+clr*4]
                for pattern in patterns:
                    for start_idx in range(len(chip_line) - 4):
                        if chip_line[start_idx:start_idx+5] == pattern:
                            seq_found[seq_name] += 1
                            seq_coords.append(coord_list[start_idx:start_idx+5])
                            found = True
                            break
                    if found:
                        break

        # Reset jokers back
        for r,c in COORDS['jk']:
            chips[r][c] = JOKER

        num_seq = sum(seq_found.values())
        if num_seq > 1 and seq_type != HOTBSEQ:
            seq_type = MULTSEQ

        if num_seq:
            return ({'num_seq': num_seq, 'orientation': [k for k,v in seq_found.items() if v], 'coords': seq_coords}, seq_type, seq_found)
        else:
            return ({}, None, {})

    def evaluate_draft_card_potential(self, state, player_id, draft_card):
        coords = COORDS.get(draft_card, [(0, 0), (0, 0)])
        chips = state.board.chips
        agent_colour = state.agents[player_id]
        
        bonus = 0

        for coord in coords:
            seq, _, seq_found = self.checkSeq(chips, agent_colour, coord)
            if seq:
                bonus += seq_found.get('4', 0) + seq_found.get('vr', 0) + seq_found.get('hz', 0) + seq_found.get('d1', 0) + seq_found.get('d2', 0) + seq_found.get('hb', 0)

        return bonus
                
    def save_weights(self):
        path = os.path.join(os.path.dirname(__file__), 'weights.json')
        with open(path, 'w') as f:
            json.dump(self.weights, f)

    def load_weights(self):
        path = os.path.join(os.path.dirname(__file__), 'weights.json')
        if os.path.exists(path):
            with open(path, 'r') as f:
                self.weights = json.load(f)
        else:
            print("weights.json not found. Starting with default weights.")
