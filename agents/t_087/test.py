import time, random
from Sequence.sequence_model import SequenceGameRule as GameRule
from Sequence.sequence_model import COORDS
from Sequence.sequence_utils import *
from copy import deepcopy

THINKTIME   = 0.8
NUM_PLAYERS = 2

class myAgent():
    def __init__(self, _id):
        self.id = _id
        self.game_rule = GameRule(NUM_PLAYERS)
    
    def SelectAction(self, actions, rootstate):
        MAX_DEPTH = 2  
        start_time = time.time()

        # Check for opponent's 4-length sequences and remove 
        opp_colour = rootstate.agents[self.id].opp_colour
        chips = rootstate.board.chips
        remove_actions = [a for a in actions if a['type'] == 'remove']
        # remove any opponent's chips at the center.
        center_positions = [(4, 4), (4, 5), (5, 4), (5, 5)]
        for a in remove_actions:
            if a['coords'] in center_positions:
                return a
        if remove_actions:
            directions = [
                (1, 0),  # vertical
                (0, 1),  # horizontal
                (1, 1),  # diagonal 
                (1, -1), # diagonal 
            ]

            for r in range(10):
                for c in range(10):
                    for dr, dc in directions:
                        coords = [(r + i*dr, c + i*dc) for i in range(4)]
                        if all(0 <= x < 10 and 0 <= y < 10 and chips[x][y] == opp_colour for x, y in coords):
                            for a in remove_actions:
                                if a['coords'] in coords:
                                    # print("Blocking opponent's 4-in-a-row:", coords)
                                    return a
                            
        # 两步的dfs ?
        stack = [(deepcopy(rootstate), [], 0, 0)]  # (state, path, reward, depth)
        best_path = []
        max_reward = -float('inf')

        while stack and time.time() - start_time < THINKTIME:
            state, path, reward_so_far, depth = stack.pop()
            if depth >= MAX_DEPTH:
                continue

            new_actions = self.game_rule.getLegalActions(state, self.id)
            for a in new_actions:
                next_state = deepcopy(state)
                next_state = self.generateSuccessor(next_state, a, self.id)
                plr_score = next_state.agents[self.id].score
                current_reward = plr_score - rootstate.agents[self.id].score
    
                draft_card = a['draft_card']
                draft_bonus = 0
                TWO_EYED_JACKS = ['jd', 'jc']
                if draft_card in TWO_EYED_JACKS:
                    draft_bonus += 100
                draft_bonus += self.card_positioning(state, self.id, COORDS.get(draft_card, [(0,0),(0,0)])[0])
                
                seq,seq_type,seq_found = self.checkSeq(state.board.chips, state.agents[self.id], COORDS.get(draft_card, [(0,0),(0,0)])[0])
                if seq:
                    draft_bonus += 3 * seq_found['2'] + 10 * seq_found['3'] + 30 * seq_found['4'] + 50 * (seq_found['vr']+ seq_found['hz']+seq_found['d1']+seq_found['d2']+seq_found['hb'])

                draft_bonus += self.card_positioning(state, self.id, COORDS.get(draft_card, [(0,0),(0,0)])[1])
                
                seq,seq_type,seq_found = self.checkSeq(state.board.chips, state.agents[self.id], COORDS.get(draft_card, [(0,0),(0,0)])[1])
                if seq:
                    draft_bonus += 3 * seq_found['2'] + 10 * seq_found['3'] + 30 * seq_found['4'] + 50 * (seq_found['vr']+ seq_found['hz']+seq_found['d1']+seq_found['d2']+seq_found['hb'])


                new_total_reward = reward_so_far + current_reward + 0.8 * draft_bonus
                new_path = path + [a]

                # Update best path if this path has higher total reward
                if new_total_reward > max_reward:
                    max_reward = new_total_reward
                    best_path = new_path

                new_depth = depth + 1

                stack.append((next_state, new_path, plr_score, new_depth))

        if best_path:
            # print("Best reward:", max_reward)
            # print("action taken ", best_path[0])
            return best_path[0]
        return actions[0]

        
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
            # ？删掉了state.board.draft.extend(state.deck.deal())
        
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
        else:
            # print("Action unrecognised.")
            pass
            
        if action['type']=='place':
            # 这里也给加了一句reward
            reward += self.card_positioning(state, agent_id, (r,c))
            # 这里多了一个seq_found, 另外他也改了checkSeq()函数
            seq,seq_type,seq_found = self.checkSeq(state.board.chips, plr_state, (r,c))
            if seq:
                #print("reward from sequence is ", 3 * seq_found['2'] + 10 * seq_found['3'] + 30 * seq_found['4'] + 50 * (seq_found['vr']+ seq_found['hz']+seq_found['d1']+seq_found['d2']+seq_found['hb']))
                # 这里改了？？？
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

    def checkSeq(self, chips, plr_state, last_coords):
        clr,sclr   = plr_state.colour, plr_state.seq_colour
        oc,os      = plr_state.opp_colour, plr_state.opp_seq_colour
        seq_type   = TRADSEQ
        seq_coords = []
        seq_found  = {'vr':0, 'hz':0, 'd1':0, 'd2':0, 'hb':0, '2':0, '3':0, '4':0}
        found      = False
        nine_chip  = lambda x,clr : len(x)==9 and len(set(x))==1 and clr in x
        lr,lc      = last_coords
        
        #All joker spaces become player chips for the purposes of sequence checking.
        for r,c in COORDS['jk']:
            chips[r][c] = clr
        
        #First, check "heart of the board" (2h, 3h, 4h, 5h). If possessed by one team, the game is over.
        coord_list = [(4,4),(4,5),(5,4),(5,5)]
        heart_chips = [chips[y][x] for x,y in coord_list]
        if EMPTY not in heart_chips and (clr in heart_chips or sclr in heart_chips) and not (oc in heart_chips or os in heart_chips):
            seq_type = HOTBSEQ
            seq_found['hb']+=2
            seq_coords.append(coord_list)
            
        #Search vertical, horizontal, and both diagonals.
        vr = [(-4,0),(-3,0),(-2,0),(-1,0),(0,0),(1,0),(2,0),(3,0),(4,0)]
        hz = [(0,-4),(0,-3),(0,-2),(0,-1),(0,0),(0,1),(0,2),(0,3),(0,4)]
        d1 = [(-4,-4),(-3,-3),(-2,-2),(-1,-1),(0,0),(1,1),(2,2),(3,3),(4,4)]
        d2 = [(-4,4),(-3,3),(-2,2),(-1,1),(0,0),(1,-1),(2,-2),(3,-3),(4,-4)]
        for seq,seq_name in [(vr,'vr'), (hz,'hz'), (d1,'d1'), (d2,'d2')]:
            coord_list = [(r+lr, c+lc) for r,c in seq]
            coord_list = [i for i in coord_list if 0<=min(i) and 9>=max(i)] #Sequences must stay on the board.
            chip_str   = ''.join([chips[r][c] for r,c in coord_list])
            #Check if there exists 4 player chips either side of new chip (counts as forming 2 sequences).
            if nine_chip(chip_str, clr):
                seq_found[seq_name]+=2
                seq_coords.append(coord_list)
            #If this potential sequence doesn't overlap an established sequence, do fast check.
            if sclr not in chip_str:
                sequence_len = 0
                start_idx    = 0
                for i in range(len(chip_str)):
                    if chip_str[i] == clr:
                        sequence_len += 1
                    else:
                        start_idx = i+1
                        sequence_len = 0
                    if sequence_len >= 5:
                        seq_found[seq_name] += 1
                        seq_coords.append(coord_list[start_idx:start_idx+5])    
                        break
                    # 这是同学加的
                    elif sequence_len == 2:
                        seq_found['2'] += 1
                        seq_coords.append(coord_list[start_idx:start_idx+2])    
                        break
                    elif sequence_len == 3:
                        seq_found['3'] += 1
                        seq_coords.append(coord_list[start_idx:start_idx+3])    
                        break
                    elif sequence_len == 4:
                        seq_found['4'] += 1
                        seq_coords.append(coord_list[start_idx:start_idx+4])    
                        break
                    #
            else: #Check for sequences of 5 player chips, with a max. 1 chip from an existing sequence.
                for pattern in [clr*5, clr*4+sclr, clr*3+sclr+clr, clr*2+sclr+clr*2, clr+sclr+clr*3, sclr+clr*4]:
                    for start_idx in range(5):
                        if chip_str[start_idx:start_idx+5] == pattern:
                            seq_found[seq_name]+=1
                            seq_coords.append(coord_list[start_idx:start_idx+5])
                            found = True
                            break
                    if found:
                        break
        
        for r,c in COORDS['jk']:
            chips[r][c] = JOKER #Joker spaces reset after sequence checking.
        
        num_seq = sum(seq_found.values())
        if num_seq > 1 and seq_type != HOTBSEQ:
            seq_type = MULTSEQ
        return ({'num_seq':num_seq, 'orientation':[k for k,v in seq_found.items() if v], 'coords':seq_coords}, seq_type,seq_found) if num_seq else (None,None,None)
