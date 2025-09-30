import numpy as np

class CentralAgent:
    """
    Centralized Q-learning agent for travel planning.
    Allocates budget among specialized agents (food, accommodation, activity)
    to maximize overall user experience.
    """
    def __init__(self, n_states, n_actions, alpha=0.05, gamma=0.8, epsilon=0.3):
        self.n_states = n_states
        self.n_actions = n_actions  # Number of different budget allocation strategies
        self.alpha = alpha  # Learning rate
        self.gamma = gamma  # Discount factor
        self.epsilon = epsilon  # Exploration rate
        self.q_table = np.zeros((n_states, n_actions))
        
        # Memory of successful allocations for each state
        self.best_allocations = {}
        
    def choose_action(self, state_idx):
        """Epsilon-greedy action selection with memory of successful strategies."""
        if self.best_allocations.get(state_idx) is not None and np.random.rand() > self.epsilon/2:
            # Use previously successful allocation with higher probability
            return self.best_allocations[state_idx]
        elif np.random.rand() < self.epsilon:
            return np.random.randint(0, self.n_actions)
        else:
            return np.argmax(self.q_table[state_idx, :])
    
    def update(self, state_idx, action, reward, next_state_idx, done):
        """Standard Q-learning update."""
        current_q = self.q_table[state_idx, action]
        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.q_table[next_state_idx, :])
        self.q_table[state_idx, action] += self.alpha * (target - current_q)
        
    def remember_successful_allocation(self, state_idx, action, reward):
        """Remember allocations that led to high utilization."""
        if reward > 0.8:  # Only remember genuinely good allocations
            self.best_allocations[state_idx] = action
        
    def allocate_budget(self, total_budget, num_days, action_idx):
        """
        Translate action index to concrete budget allocation among specialized agents.
        Actions represent different budget allocation strategies.
        
        Returns:
            dict: Budget allocation for food, accommodation, and activities
        """
        # Define different budget allocation strategies
        # These allocation ratios could be learned or predefined
        allocation_strategies = [
            # food, accommodation, activity
            [0.3, 0.5, 0.2],     # Strategy 0: Accommodation-focused
            [0.4, 0.4, 0.2],     # Strategy 1: Balanced food and accommodation
            [0.2, 0.4, 0.4],     # Strategy 2: Experience-focused (activities)
            [0.4, 0.3, 0.3],     # Strategy 3: Food-focused
            [0.33, 0.33, 0.34],  # Strategy 4: Perfectly balanced
            [0.35, 0.35, 0.3],   # Strategy 5: Balanced with slight food/hotel priority
            [0.3, 0.35, 0.35],   # Strategy 6: Balanced with slight hotel/activity priority
            [0.45, 0.25, 0.3],   # Strategy 7: Food-heavy allocation
            [0.5, 0.35, 0.15],   # Strategy 8: Hotel and food heavy
            [0.4, 0.45, 0.15],   # Strategy 9: Hotel focused (for expensive cities)
            [0.3, 0.3, 0.4],     # Strategy 10: Activity focused (for tourism cities)
            [0.25, 0.4, 0.35]    # Strategy 11: Hotel and activity focused
        ]
        
        # Get the selected allocation
        if action_idx < len(allocation_strategies):
            allocation = allocation_strategies[action_idx]
        else:
            # Fallback to balanced allocation
            allocation = allocation_strategies[4]  # Perfectly balanced
        
        daily_budget = total_budget / num_days
        
        return {
            "food_budget": daily_budget * allocation[0] * num_days,
            "accommodation_budget": daily_budget * allocation[1] * num_days,
            "activity_budget": daily_budget * allocation[2] * num_days
        }
    
    def reallocate_budget(self, total_budget, num_days, original_allocation, used_food_budget, used_activity_budget):
        """
        Dynamically reallocate unused budget from food and activities to accommodation.
        
        Args:
            total_budget: Total trip budget
            num_days: Number of days
            original_allocation: Original budget allocation
            used_food_budget: Actual amount spent on food
            used_activity_budget: Actual amount spent on activities
            
        Returns:
            dict: Updated budget allocation
        """
        # Calculate unused budget from food and activities
        unused_food_budget = original_allocation["food_budget"] - used_food_budget
        unused_activity_budget = original_allocation["activity_budget"] - used_activity_budget
        
        # Ensure we don't use negative values (in case of overspending)
        unused_food_budget = max(0, unused_food_budget)
        unused_activity_budget = max(0, unused_activity_budget)
        
        # Calculate total unused budget
        total_unused = unused_food_budget + unused_activity_budget
        
        # Update accommodation budget with unused budget
        new_accommodation_budget = original_allocation["accommodation_budget"] + total_unused
        
        # Create new allocation
        new_allocation = {
            "food_budget": used_food_budget,
            "accommodation_budget": new_accommodation_budget,
            "activity_budget": used_activity_budget
        }
        
        return new_allocation