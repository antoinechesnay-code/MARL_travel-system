import numpy as np

class SpecializedAgent:
    """
    Base class for specialized agents (Food, Accommodation, Activity).
    Each agent recommends items within its domain based on allocated budget.
    """
    def __init__(self, n_states, n_actions, alpha=0.05, gamma=0.8, epsilon=0.3):
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = np.zeros((n_states, n_actions))
        
    def choose_action(self, state_idx):
        """Epsilon-greedy action selection."""
        if np.random.rand() < self.epsilon:
            return np.random.randint(0, self.n_actions)
        else:
            return np.argmax(self.q_table[state_idx, :])
    
    def update(self, state_idx, action, reward, next_state_idx, done):
        """Standard Q-learning update with domain-specific reward."""
        current_q = self.q_table[state_idx, action]
        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.q_table[next_state_idx, :])
        self.q_table[state_idx, action] += self.alpha * (target - current_q)


class FoodAgent(SpecializedAgent):
    """
    Agent for recommending restaurants based on allocated food budget.
    Optimizes for quality, variety, and budget adherence.
    """
    def __init__(self, n_states, n_actions, restaurant_data, alpha=0.05, gamma=0.8, epsilon=0.3):
        super().__init__(n_states, n_actions, alpha, gamma, epsilon)
        self.restaurant_data = restaurant_data
        
        # Check and validate column names
        required_cols = ['City', 'Restaurant', 'Cost', 'Rating']
        self._validate_columns(required_cols)
    
    def _validate_columns(self, required_cols):
        """Validate that the dataframe has the required columns."""
        missing_cols = [col for col in required_cols if col not in self.restaurant_data.columns]
        if missing_cols:
            raise ValueError(f"Restaurant data missing required columns: {missing_cols}")
    
    def get_recommendation(self, city, budget, action_idx):
        """
        Get restaurant recommendations based on the chosen action.
        Actions map to different restaurant selection strategies.
        
        Returns:
            list: Recommended restaurants that fit within the budget
        """
        # Filter restaurants by city
        city_restaurants = self.restaurant_data[self.restaurant_data['City'] == city].copy()
        
        if city_restaurants.empty:
            return []
            
        # Sort by cost or rating based on action_idx
        if action_idx == 0:  # Budget-focused
            sorted_restaurants = city_restaurants.sort_values('Cost')
        elif action_idx == 1:  # Rating-focused
            sorted_restaurants = city_restaurants.sort_values('Rating', ascending=False)
        else:  # Balanced
            # Normalize cost and rating
            city_restaurants.loc[:, 'Normalized_Cost'] = (city_restaurants['Cost'] - city_restaurants['Cost'].min()) / \
                                              (city_restaurants['Cost'].max() - city_restaurants['Cost'].min() + 1e-10)
            city_restaurants.loc[:, 'Normalized_Rating'] = (city_restaurants['Rating'] - city_restaurants['Rating'].min()) / \
                                                 (city_restaurants['Rating'].max() - city_restaurants['Rating'].min() + 1e-10)
            # Calculate score (lower cost and higher rating is better)
            city_restaurants.loc[:, 'Score'] = city_restaurants['Normalized_Rating'] - city_restaurants['Normalized_Cost']
            sorted_restaurants = city_restaurants.sort_values('Score', ascending=False)
        
        # Select restaurants within budget - modified to maximize budget usage
        recommendations = []
        remaining_budget = budget
        
        # First pass: Select highest value restaurants within budget
        for _, restaurant in sorted_restaurants.iterrows():
            if restaurant['Cost'] <= remaining_budget:
                recommendations.append({
                    'name': restaurant['Restaurant'],
                    'cost': restaurant['Cost'],
                    'rating': restaurant['Rating'],
                    'cuisine': restaurant.get('Cuisine Type', 'Not specified')  # Added cuisine type if available
                })
                remaining_budget -= restaurant['Cost']
            
            # Stop if we have enough core recommendations
            if len(recommendations) >= 3:
                break
        
        # Second pass: Budget-filling phase for remaining budget
        # Sort remaining options by cost in descending order to use as much budget as possible
        if remaining_budget > 0 and len(recommendations) < 5:  # Allow up to 5 restaurants total
            # Create a copy to avoid modifying the original
            remaining_restaurants = sorted_restaurants.copy()
            
            # Remove already selected restaurants
            selected_names = [r['name'] for r in recommendations]
            remaining_restaurants = remaining_restaurants[~remaining_restaurants['Restaurant'].isin(selected_names)]
            
            # Sort by cost descending to fill budget efficiently
            budget_fillers = remaining_restaurants.sort_values('Cost', ascending=False)
            
            # Add budget-filling restaurants
            for _, restaurant in budget_fillers.iterrows():
                if restaurant['Cost'] <= remaining_budget and len(recommendations) < 5:
                    recommendations.append({
                        'name': restaurant['Restaurant'],
                        'cost': restaurant['Cost'],
                        'rating': restaurant['Rating'],
                        'cuisine': restaurant.get('Cuisine Type', 'Not specified')
                    })
                    remaining_budget -= restaurant['Cost']
        
        # Third pass: For any remaining budget, add small restaurants to maximize utilization
        if remaining_budget > 5 and len(recommendations) < 7:  # Allow even more recommendations
            # Remove already selected restaurants (from first and second passes)
            selected_names = [r['name'] for r in recommendations]
            remaining_restaurants = sorted_restaurants[~sorted_restaurants['Restaurant'].isin(selected_names)]
            
            # Sort all remaining options by cost in ascending order to find any that fit
            budget_fillers_small = remaining_restaurants.sort_values('Cost', ascending=True)
            
            # Add these smaller items to use up any final budget
            for _, restaurant in budget_fillers_small.iterrows():
                if restaurant['Cost'] <= remaining_budget and len(recommendations) < 7:
                    recommendations.append({
                        'name': restaurant['Restaurant'],
                        'cost': restaurant['Cost'],
                        'rating': restaurant['Rating'],
                        'cuisine': restaurant.get('Cuisine Type', 'Not specified')
                    })
                    remaining_budget -= restaurant['Cost']
        
        return recommendations


class AccommodationAgent(SpecializedAgent):
    """
    Agent for recommending hotels based on allocated accommodation budget.
    Optimizes for quality, price, and finding suitable accommodation.
    """
    def __init__(self, n_states, n_actions, hotel_data, alpha=0.05, gamma=0.8, epsilon=0.3):
        super().__init__(n_states, n_actions, alpha, gamma, epsilon)
        self.hotel_data = hotel_data
        
        # Check and validate column names
        required_cols = ['City', 'Hotel', 'Cost', 'Rating']
        self._validate_columns(required_cols)
    
    def _validate_columns(self, required_cols):
        """Validate that the dataframe has the required columns."""
        missing_cols = [col for col in required_cols if col not in self.hotel_data.columns]
        if missing_cols:
            raise ValueError(f"Hotel data missing required columns: {missing_cols}")
    
    def get_recommendation(self, city, budget, num_days, action_idx):
        """
        Get hotel recommendations based on the chosen action.
        
        Returns:
            dict: Recommended hotel that fits within the budget
        """
        # Filter hotels by city
        city_hotels = self.hotel_data[self.hotel_data['City'] == city].copy()
        
        if city_hotels.empty:
            return None
            
        # Daily accommodation budget
        daily_budget = budget / num_days
        
        # Filter by daily cost - increase margin slightly to consider more options
        affordable_hotels = city_hotels[city_hotels['Cost'] <= daily_budget * 1.05].copy()
        
        if affordable_hotels.empty:
            # Try with even greater margin in case we're just slightly over
            affordable_hotels = city_hotels[city_hotels['Cost'] <= daily_budget * 1.1].copy()
            
            if affordable_hotels.empty:
                return None
            
        # Sort based on action_idx
        if action_idx == 0:  # Budget-focused
            sorted_hotels = affordable_hotels.sort_values('Cost')
        elif action_idx == 1:  # Rating-focused
            sorted_hotels = affordable_hotels.sort_values('Rating', ascending=False)
        else:  # Balanced
            # Normalize cost and rating
            affordable_hotels.loc[:, 'Normalized_Cost'] = (affordable_hotels['Cost'] - affordable_hotels['Cost'].min()) / \
                                               (affordable_hotels['Cost'].max() - affordable_hotels['Cost'].min() + 1e-10)
            affordable_hotels.loc[:, 'Normalized_Rating'] = (affordable_hotels['Rating'] - affordable_hotels['Rating'].min()) / \
                                                  (affordable_hotels['Rating'].max() - affordable_hotels['Rating'].min() + 1e-10)
            # Calculate score - prioritize high ratings while maintaining reasonable costs
            affordable_hotels.loc[:, 'Score'] = 1.5 * affordable_hotels['Normalized_Rating'] - affordable_hotels['Normalized_Cost']
            sorted_hotels = affordable_hotels.sort_values('Score', ascending=False)
        
        # Return the best hotel
        if not sorted_hotels.empty:
            hotel = sorted_hotels.iloc[0]
            return {
                'name': hotel['Hotel'],
                'cost_per_day': hotel['Cost'],
                'total_cost': hotel['Cost'] * num_days,
                'rating': hotel['Rating'],
                'location': hotel.get('Location Coordinates', '')
            }
            
        return None


class ActivityAgent(SpecializedAgent):
    """
    Agent for recommending activities based on allocated activity budget.
    Optimizes for variety, quality, and budget adherence.
    """
    def __init__(self, n_states, n_actions, activity_data, alpha=0.05, gamma=0.8, epsilon=0.3):
        super().__init__(n_states, n_actions, alpha, gamma, epsilon)
        self.activity_data = activity_data
        
        # Check and validate column names
        required_cols = ['City', 'Activity', 'Cost', 'Rating']
        self._validate_columns(required_cols)
    
    def _validate_columns(self, required_cols):
        """Validate that the dataframe has the required columns."""
        missing_cols = [col for col in required_cols if col not in self.activity_data.columns]
        if missing_cols:
            raise ValueError(f"Activity data missing required columns: {missing_cols}")
    
    def get_recommendation(self, city, budget, action_idx):
        """
        Get activity recommendations based on the chosen action.
        
        Returns:
            list: Recommended activities that fit within the budget
        """
        # Filter activities by city
        city_activities = self.activity_data[self.activity_data['City'] == city].copy()
        
        if city_activities.empty:
            return []
            
        # Sort based on action_idx
        if action_idx == 0:  # Budget-focused
            sorted_activities = city_activities.sort_values('Cost')
        elif action_idx == 1:  # Rating-focused
            sorted_activities = city_activities.sort_values('Rating', ascending=False)
        else:  # Balanced
            # Normalize cost and rating
            city_activities.loc[:, 'Normalized_Cost'] = (city_activities['Cost'] - city_activities['Cost'].min()) / \
                                             (city_activities['Cost'].max() - city_activities['Cost'].min() + 1e-10)
            city_activities.loc[:, 'Normalized_Rating'] = (city_activities['Rating'] - city_activities['Rating'].min()) / \
                                                (city_activities['Rating'].max() - city_activities['Rating'].min() + 1e-10)
            # Calculate score - prioritize high ratings
            city_activities.loc[:, 'Score'] = 1.5 * city_activities['Normalized_Rating'] - city_activities['Normalized_Cost']
            sorted_activities = city_activities.sort_values('Score', ascending=False)
        
        # Select activities within budget - modified to maximize budget usage
        recommendations = []
        remaining_budget = budget
        
        # First pass: Select highest value activities
        for _, activity in sorted_activities.iterrows():
            if activity['Cost'] <= remaining_budget:
                recommendations.append({
                    'name': activity['Activity'],
                    'cost': activity['Cost'],
                    'rating': activity['Rating'],
                    'location': activity.get('Location Coordinates', '')
                })
                remaining_budget -= activity['Cost']
            
            # Stop if we have enough core recommendations
            if len(recommendations) >= 5:
                break
        
        # Second pass: Budget-filling phase for remaining budget
        # Only attempt to fill budget if we have significant remaining budget (more than 10% of original)
        if remaining_budget > (budget * 0.1) and len(recommendations) < 8:  # Allow up to 8 activities total
            # Create a copy to avoid modifying the original
            remaining_activities = sorted_activities.copy()
            
            # Remove already selected activities
            selected_names = [a['name'] for a in recommendations]
            remaining_activities = remaining_activities[~remaining_activities['Activity'].isin(selected_names)]
            
            # Sort by cost descending to fill budget efficiently
            budget_fillers = remaining_activities.sort_values('Cost', ascending=False)
            
            # Add budget-filling activities
            for _, activity in budget_fillers.iterrows():
                if activity['Cost'] <= remaining_budget and len(recommendations) < 8:
                    recommendations.append({
                        'name': activity['Activity'],
                        'cost': activity['Cost'],
                        'rating': activity['Rating'],
                        'location': activity.get('Location Coordinates', '')
                    })
                    remaining_budget -= activity['Cost']
                    
                    # Don't keep a buffer anymore - use as much budget as possible
                    if remaining_budget < 5:  # Very small amount remaining
                        break
        
        # Third pass: For any remaining budget, add small activities to maximize utilization
        if remaining_budget > 5 and len(recommendations) < 10:  # Allow even more recommendations
            # Create a copy of the original activities
            remaining_small_activities = sorted_activities.copy()
            
            # Remove already selected activities (from first and second passes)
            selected_names = [a['name'] for a in recommendations]
            remaining_small_activities = remaining_small_activities[~remaining_small_activities['Activity'].isin(selected_names)]
            
            # Sort remaining activities by cost in ascending order
            small_options = remaining_small_activities.sort_values('Cost', ascending=True)
            
            # Add these smaller activities to fill the budget
            for _, activity in small_options.iterrows():
                if activity['Cost'] <= remaining_budget and len(recommendations) < 10:
                    recommendations.append({
                        'name': activity['Activity'],
                        'cost': activity['Cost'],
                        'rating': activity['Rating'],
                        'location': activity.get('Location Coordinates', '')
                    })
                    remaining_budget -= activity['Cost']
        
        return recommendations