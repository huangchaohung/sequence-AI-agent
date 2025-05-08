import time, random
from Sequence.sequence_model import SequenceGameRule as GameRule
from Sequence.sequence_model import COORDS
from Sequence.sequence_utils import *
from copy import deepcopy

THINKTIME   = 0.9
NUM_PLAYERS = 2

class myAgent():
    def __init__(self, _id):
        self.id = _id
        self.game_rule = GameRule(NUM_PLAYERS)
    
    # Execute an action and return if a reward is obtained
    def check_reward(self, state, action):
        score = state.agents[self.id].score
        state = self.generateSuccessor(state, action, self.id) #using a modified version of generateSuccessor for path planning
        
        # check if reward is obtained by comparing the score before and after the action
        reward_obtained = state.agents[self.id].score > score 
        return reward_obtained

    # Use DFS to find if any sequence of actions will result in a reward
    # Return the first action that can lead to a new reward
    def SelectAction(self, actions, rootstate):
        start_time = time.time()
        stack = [(deepcopy(rootstate), [])] # using stack structure for DFS 
        
        # DFS main body
        while stack and time.time()-start_time < THINKTIME:
            state, path = stack.pop()
            new_actions = self.game_rule.getLegalActions(state, self.id)
            
            for a in new_actions:
                next_state = deepcopy(state)
                next_path  = path + [a]
                if self.check_reward(next_state, a):
                    return next_path[0] 
                else:
                    stack.append((next_state, next_path))
        
        return random.choice(actions) # return random actions if no rewards are available in the near future
        
    # a modified version of generateSuccessor to omit drawing from the deck and only focus on using the cards in hand   
    def generateSuccessor(self, state, action, agent_id):
        state.board.new_seq = False
        plr_state = state.agents[agent_id]
        plr_state.last_action = action #Record last action such that other agents can make use of this information.
        reward = 0
                
        #Update agent state. Take the card in play from the agent, discard, draw the selected draft, deal a new draft.
        #If agent was allowed to trade but chose not to, there is no card played, and hand remains the same.
        card  = action['play_card']
        draft = action['draft_card']
        if card:
            plr_state.hand.remove(card)                 #Remove card from hand.
            plr_state.discard = card                    #Add card to discard pile.
            state.deck.discards.append(card)            #Add card to global list of discards (some agents might find tracking this helpful).
            state.board.draft.remove(draft)             #Remove draft from draft selection.
            plr_state.hand.append(draft)                #Add draft to player hand.
        
        #If action was to trade in a dead card, action is complete, and agent gets to play another card.
        if action['type']=='trade':
            plr_state.trade = True #Switch trade flag to prohibit agent performing a second trade this turn.
            plr_state.agent_trace.action_reward.append((action,reward)) #Log this turn's action and score (zero).
            return state

        #Update Sequence board. If action was to place/remove a marker, add/subtract it from the board.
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
            print("Action unrecognised.")
            
        #Check if a sequence has just been completed. If so, upgrade chips to special sequence chips.
        if action['type']=='place':
            seq,seq_type = self.game_rule.checkSeq(state.board.chips, plr_state, (r,c))
            if seq:
                reward += seq['num_seq']
                state.board.new_seq = seq_type
                for sequence in seq['coords']:
                    for r,c in sequence:
                        if state.board.chips[r][c] != JOKER: #Joker spaces stay jokers.
                            state.board.chips[r][c] = plr_state.seq_colour
                            try:
                                state.board.plr_coords[plr_state.colour].remove(action['coords'])
                            except: #Chip coords were already removed with the first sequence.
                                pass
                plr_state.completed_seqs += seq['num_seq']
                plr_state.seq_orientations.extend(seq['orientation'])
                
        plr_state.trade = False #Reset trade flag if agent has completed a full turn.
        plr_state.agent_trace.action_reward.append((action,reward)) #Log this turn's action and any resultant score.
        plr_state.score += reward
        return state

# END FILE -----------------------------------------------------------------------------------------------------------#