import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple

class TravelEnv:
    """
    Environment for travel planning with multiple specialized agents.
    The state is derived from user preferences and budget allocations.
    Each agent receives a domain-specific reward based on its performance.
    """
    def __init__(self, food_data: pd.DataFrame, hotel_data: pd.DataFrame, activity_data: pd.DataFrame, 
                 budget_bin_edges: List[float], days_bin_edges: List[int], min_cost_data_path: str = "data/UK_Min_Cost_Per_Day.csv"):
        """
        Initialize the travel planning environment.
        
        Args:
            food_data: DataFrame containing restaurant data
            hotel_data: DataFrame containing hotel data
            activity_data: DataFrame containing activity data
            budget_bin_edges: Bin edges for discretizing the total budget
            days_bin_edges: Bin edges for discretizing the number of days
            min_cost_data_path: Path to CSV file containing minimum cost per day data
        """
        self.food_data = food_data
        self.hotel_data = hotel_data
        self.activity_data = activity_data
        
        # Load minimum cost per day data
        try:
            self.min_cost_data = pd.read_csv(min_cost_data_path)
            print(f"Loaded minimum cost per day data for {len(self.min_cost_data)} cities")
        except Exception as e:
            print(f"Warning: Could not load minimum cost data: {e}")
            self.min_cost_data = None
        
        # Discretization parameters
        self.budget_bin_edges = budget_bin_edges
        self.days_bin_edges = days_bin_edges
        self.num_budget_bins = len(budget_bin_edges) - 1
        self.num_days_bins = len(days_bin_edges) - 1
        
        # State space size
        self.num_states = self.num_budget_bins * self.num_days_bins
        
        # Current state information
        self.current_preferences = None
        self.current_city = None
        self.budget_check_result = None
        
    def get_min_costs(self, city: str) -> Dict[str, float]:
        """
        Get minimum costs for a city from the minimum cost dataset.
        
        Args:
            city: The destination city
            
        Returns:
            Dict containing minimum costs for activities, hotel, restaurant and total
        """
        result = {
            "min_activity_cost": 0,
            "min_hotel_cost": 0,
            "min_restaurant_cost": 0,
            "min_total_cost": 0
        }
        
        if self.min_cost_data is None:
            return result
        
        # Find the city in the minimum cost data
        city_data = self.min_cost_data[self.min_cost_data['City'] == city]
        
        if city_data.empty:
            return result
        
        # Extract minimum costs
        result["min_activity_cost"] = city_data['Min Activity Cost'].values[0]
        result["min_hotel_cost"] = city_data['Min Hotel Cost'].values[0]
        result["min_restaurant_cost"] = city_data['Min Restaurant Cost'].values[0]
        result["min_total_cost"] = city_data['Min Total Cost per Day'].values[0]
        
        return result
        
    def check_minimum_budget(self, city: str, budget: float, days: int) -> Dict[str, Any]:
        """
        Check if the budget meets the minimum requirements for the city.
        
        Args:
            city: The destination city
            budget: Total budget
            days: Number of days
            
        Returns:
            Dict containing:
            - is_sufficient: Boolean indicating if budget is sufficient
            - min_required: Minimum required budget for the stay
            - min_per_day: Minimum cost per day
            - min_costs: Dictionary with minimum costs for each category
            - suggested_cities: List of cities that fit within the budget (if original doesn't)
        """
        min_costs = self.get_min_costs(city)
        
        result = {
            "is_sufficient": True,
            "min_required": 0,
            "min_per_day": 0,
            "min_costs": min_costs,
            "suggested_cities": []
        }
        
        if self.min_cost_data is None:
            return result
        
        # Check if we found the city in the minimum cost data
        if min_costs["min_total_cost"] == 0:
            return result
        
        # Get minimum cost per day
        min_per_day = min_costs["min_total_cost"]
        min_required = min_per_day * days
        
        # Set values in result
        result["min_per_day"] = min_per_day
        result["min_required"] = min_required
        
        # Check if budget is sufficient
        if budget < min_required:
            result["is_sufficient"] = False
            
            # Find cities that fit within the budget
            if self.min_cost_data is not None:
                daily_budget = budget / days
                affordable_cities = self.min_cost_data[self.min_cost_data['Min Total Cost per Day'] <= daily_budget]
                
                if not affordable_cities.empty:
                    result["suggested_cities"] = affordable_cities['City'].tolist()
        
        return result
        
    def reset(self, user_preferences: Dict[str, Any]) -> int:
        """
        Reset the environment with new user preferences.
        
        Args:
            user_preferences: Dictionary containing user preferences
                - city: Destination city
                - budget: Total budget
                - days: Number of days
        
        Returns:
            int: State index for the current user preferences
        """
        self.current_preferences = user_preferences
        self.current_city = user_preferences.get("city")
        
        # Calculate state index based on budget and days
        state_idx = self.to_state_index(
            user_preferences.get("budget", 1000), 
            user_preferences.get("days", 3)
        )
        
        # Check if budget meets minimum requirements
        self.budget_check_result = self.check_minimum_budget(
            self.current_city,
            user_preferences.get("budget", 1000),
            user_preferences.get("days", 3)
        )
        
        return state_idx
        
    def to_state_index(self, budget: float, days: int) -> int:
        """
        Discretize budget and number of days into a single state index.
        
        Args:
            budget: Total budget
            days: Number of days
            
        Returns:
            int: State index
        """
        budget_bin = np.digitize([budget], self.budget_bin_edges)[0] - 1
        days_bin = np.digitize([days], self.days_bin_edges)[0] - 1
        
        # Clip to ensure valid bin indices
        budget_bin = np.clip(budget_bin, 0, self.num_budget_bins - 1)
        days_bin = np.clip(days_bin, 0, self.num_days_bins - 1)
        
        # Calculate 1D state index
        return budget_bin * self.num_days_bins + days_bin
        
    def step(self, allocation_action: int, food_action: int, hotel_action: int, activity_action: int, 
             central_agent, food_agent, hotel_agent, activity_agent) -> Tuple[int, Dict[str, float], bool, Dict[str, Any]]:
        """
        Execute a step in the environment by taking actions with all agents.
        
        Args:
            allocation_action: Budget allocation strategy chosen by central agent
            food_action: Food selection strategy chosen by food agent
            hotel_action: Hotel selection strategy chosen by hotel agent
            activity_action: Activity selection strategy chosen by activity agent
            central_agent: The central agent object
            food_agent: The food agent object
            hotel_agent: The hotel agent object
            activity_agent: The activity agent object
            
        Returns:
            Tuple containing:
            - Next state index (None as episode ends after one step)
            - Dictionary of agent-specific rewards
            - Done flag (always True)
            - Info dictionary
        """
        # Extract user preferences
        city = self.current_preferences.get("city")
        budget = self.current_preferences.get("budget")
        days = self.current_preferences.get("days")
        
        # Include budget check result in info dictionary
        info = {
            "city": city,
            "budget": budget,
            "days": days,
            "budget_check_result": self.budget_check_result,
            "reallocation_performed": False
        }
        
        # Initialize agent-specific rewards
        rewards = {
            "central_reward": 0.0,
            "food_reward": 0.0,
            "hotel_reward": 0.0,
            "activity_reward": 0.0,
            "global_reward": 0.0  # Still keep a global reward for tracking
        }
        
        # If budget is insufficient according to minimum cost data, return early with penalties
        if not self.budget_check_result["is_sufficient"]:
            info["budget_allocation"] = {}
            info["food_recommendations"] = []
            info["hotel_recommendation"] = None
            info["activity_recommendations"] = []
            info["total_cost"] = 0
            info["budget_utilization"] = 0
            
            # Add penalties for insufficient budget - central agent gets the heaviest penalty
            # since it's primarily responsible for city/budget alignment
            rewards["central_reward"] = -5.0
            rewards["food_reward"] = -2.0
            rewards["hotel_reward"] = -2.0
            rewards["activity_reward"] = -2.0
            rewards["global_reward"] = -5.0
            
            return None, rewards, True, info
        
        # Get budget allocation from central agent
        budget_allocation = central_agent.allocate_budget(budget, days, allocation_action)
        info["budget_allocation"] = budget_allocation.copy()  # Store original allocation
        
        # Step 1: Get food and activity recommendations first
        food_recommendations = food_agent.get_recommendation(
            city, 
            budget_allocation["food_budget"],
            food_action
        )
        
        activity_recommendations = activity_agent.get_recommendation(
            city, 
            budget_allocation["activity_budget"],
            activity_action
        )
        
        # Step 2: Get hotel recommendation
        hotel_recommendation = hotel_agent.get_recommendation(
            city, 
            budget_allocation["accommodation_budget"],
            days,
            hotel_action
        )
        
        # Step 3: If no hotel found, try to reallocate unused budget
        reallocated_budget = None
        if hotel_recommendation is None:
            # Calculate used budgets
            used_food_budget = sum(item.get("cost", 0) for item in food_recommendations)
            used_activity_budget = sum(item.get("cost", 0) for item in activity_recommendations)
            
            # Reallocate unused budget to accommodation
            new_allocation = central_agent.reallocate_budget(
                budget, days, budget_allocation, 
                used_food_budget, used_activity_budget
            )
            
            # Save the original allocation for computing rewards
            reallocated_budget = new_allocation["accommodation_budget"] - budget_allocation["accommodation_budget"]
            
            # Try again with new budget allocation
            hotel_recommendation = hotel_agent.get_recommendation(
                city, 
                new_allocation["accommodation_budget"],
                days,
                hotel_action
            )
            
            # Update info if reallocation was performed
            if new_allocation["accommodation_budget"] > budget_allocation["accommodation_budget"]:
                info["reallocation_performed"] = True
                info["original_allocation"] = budget_allocation.copy()
                budget_allocation = new_allocation
                info["budget_allocation"] = budget_allocation
        
        # Store recommendations in info dictionary
        info["food_recommendations"] = food_recommendations
        info["hotel_recommendation"] = hotel_recommendation
        info["activity_recommendations"] = activity_recommendations
        
        # Calculate initial costs
        food_cost = sum(item.get("cost", 0) for item in food_recommendations)
        hotel_cost = hotel_recommendation.get("total_cost", 0) if hotel_recommendation else 0
        activity_cost = sum(item.get("cost", 0) for item in activity_recommendations)
        
        # Check if we need to perform final budget redistribution
        total_cost = food_cost + hotel_cost + activity_cost
        initial_utilization = total_cost / budget if budget > 0 else 0
        
        # Enhanced final budget redistribution if utilization is below 90%
        # This is done only if we have found a hotel (the most essential component)
        if hotel_recommendation is not None and initial_utilization < 0.9:
            remaining_budget = budget - total_cost
            
            # If we have ANY significant budget remaining, try to use it
            if remaining_budget > 20:  # Lower threshold to ensure we use almost all budget
                # More aggressive redistribution - give 70% to activities instead of 60%
                extra_activity_budget = remaining_budget * 0.7
                extra_food_budget = remaining_budget * 0.3
                
                # Use "budget-focused" action (0) to maximize item count
                extra_food_recs = food_agent.get_recommendation(
                    city,
                    extra_food_budget,
                    0  # Use budget-focused action
                )
                
                # Get additional activity recommendations with extra budget
                extra_activity_recs = activity_agent.get_recommendation(
                    city,
                    extra_activity_budget,
                    0  # Use budget-focused action
                )
                
                # Add new recommendations to existing ones, avoiding duplicates
                food_names = {item.get("name") for item in food_recommendations}
                for item in extra_food_recs:
                    if item.get("name") not in food_names:
                        food_recommendations.append(item)
                        food_names.add(item.get("name"))
                
                activity_names = {item.get("name") for item in activity_recommendations}
                for item in extra_activity_recs:
                    if item.get("name") not in activity_names:
                        activity_recommendations.append(item)
                        activity_names.add(item.get("name"))
                
                # Update food and activity costs
                food_cost = sum(item.get("cost", 0) for item in food_recommendations)
                activity_cost = sum(item.get("cost", 0) for item in activity_recommendations)
                
                # Update info with new recommendations
                info["food_recommendations"] = food_recommendations
                info["activity_recommendations"] = activity_recommendations
                info["budget_redistribution_performed"] = True
        
        # Calculate final total cost and utilization
        total_cost = food_cost + hotel_cost + activity_cost
        budget_utilization = total_cost / budget if budget > 0 else 0
        
        # Calculate average ratings
        food_ratings = [item.get("rating", 0) for item in food_recommendations if "rating" in item]
        food_avg_rating = sum(food_ratings) / len(food_ratings) if food_ratings else 0
        
        hotel_rating = hotel_recommendation.get("rating", 0) if hotel_recommendation else 0
        
        activity_ratings = [item.get("rating", 0) for item in activity_recommendations if "rating" in item]
        activity_avg_rating = sum(activity_ratings) / len(activity_ratings) if activity_ratings else 0
        
        # Store additional information in info dictionary
        info["total_cost"] = total_cost
        info["budget_utilization"] = budget_utilization
        info["food_avg_rating"] = food_avg_rating
        info["hotel_rating"] = hotel_rating
        info["activity_avg_rating"] = activity_avg_rating
        info["min_hotel_cost"] = self.budget_check_result["min_costs"]["min_hotel_cost"] * days
        
        # Calculate agent-specific rewards
        
        # 1. Central Agent Reward Components
        # - Budget allocation effectiveness
        # - Overall budget utilization
        # - Success in finding accommodation
        
        # Budget utilization component for central agent - simplified linear reward
        if budget_utilization > 1.0:
            # Less severe penalty for slight overspending
            budget_reward = -2.0 * (budget_utilization - 1.0)**2  # Quadratic penalty
        else:
            # Linear reward that increases all the way to 100% utilization
            budget_reward = 5.0 * budget_utilization  # Direct proportional reward
        
        # Allocation effectiveness: Did the initial allocation work or require reallocation?
        allocation_effectiveness = -2.0 if info["reallocation_performed"] else 1.0
        
        # Severe penalty if no hotel found even after reallocation
        hotel_found_reward = -4.0 if hotel_recommendation is None else 1.0
        
        # Compute central agent reward
        central_reward = (0.5 * budget_reward) + (0.25 * allocation_effectiveness) + (0.25 * hotel_found_reward)
        
        # 2. Food Agent Reward Components
        # - Quality (ratings)
        # - Variety (number of recommendations)
        # - Budget adherence
        
        # Food quality reward
        food_quality_reward = food_avg_rating / 5.0  # Normalize to 0-1 scale
        
        # Food variety reward
        food_variety_reward = min(1.0, len(food_recommendations) / 3.0)  # Normalize to 0-1 scale
        
        # Food budget adherence - simplified reward function
        food_budget = budget_allocation["food_budget"]
        food_budget_utilization = food_cost / food_budget if food_budget > 0 else 0
        
        if food_budget_utilization > 1.0:
            # Penalty for exceeding food budget - less severe
            food_budget_reward = -1.5 * (food_budget_utilization - 1.0)
        else:
            # Linear reward for budget utilization
            food_budget_reward = 3.0 * food_budget_utilization
        
        # Compute food agent reward
        food_reward = (0.3 * food_quality_reward) + (0.2 * food_variety_reward) + (0.5 * food_budget_reward)
        
        # 3. Hotel Agent Reward Components
        # - Found a hotel or not
        # - Hotel quality (rating)
        # - Budget adherence
        
        if hotel_recommendation is None:
            # Severe penalty if no hotel found
            hotel_reward = -4.0
        else:
            # Hotel quality reward
            hotel_quality_reward = hotel_rating / 5.0  # Normalize to 0-1 scale
            
            # Hotel budget adherence - simplified
            hotel_budget = budget_allocation["accommodation_budget"]
            hotel_budget_utilization = hotel_cost / hotel_budget if hotel_budget > 0 else 0
            
            if hotel_budget_utilization > 1.0:
                # Penalty for exceeding hotel budget - less severe
                hotel_budget_reward = -1.5 * (hotel_budget_utilization - 1.0)
            else:
                # Linear reward for budget utilization
                hotel_budget_reward = 3.0 * hotel_budget_utilization
            
            # Bonus if hotel was found with initial allocation (no reallocation needed)
            reallocation_factor = 0.0 if info["reallocation_performed"] else 1.0
            
            # Compute hotel agent reward
            hotel_reward = (0.3 * hotel_quality_reward) + (0.5 * hotel_budget_reward) + (0.2 * reallocation_factor)
        
        # 4. Activity Agent Reward Components
        # - Quality (ratings)
        # - Variety (number of recommendations)
        # - Budget adherence
        
        # Activity quality reward
        activity_quality_reward = activity_avg_rating / 5.0  # Normalize to 0-1 scale
        
        # Activity variety reward
        activity_variety_reward = min(1.0, len(activity_recommendations) / 5.0)  # Normalize to 0-1 scale
        
        # Activity budget adherence - simplified
        activity_budget = budget_allocation["activity_budget"]
        activity_budget_utilization = activity_cost / activity_budget if activity_budget > 0 else 0
        
        if activity_budget_utilization > 1.0:
            # Penalty for exceeding activity budget - less severe
            activity_budget_reward = -1.5 * (activity_budget_utilization - 1.0)
        else:
            # Linear reward for budget utilization
            activity_budget_reward = 3.0 * activity_budget_utilization
        
        # Compute activity agent reward
        activity_reward = (0.3 * activity_quality_reward) + (0.2 * activity_variety_reward) + (0.5 * activity_budget_reward)
        
        # Store all reward components in info for debugging
        info["budget_reward"] = budget_reward
        info["allocation_effectiveness"] = allocation_effectiveness
        info["hotel_found_reward"] = hotel_found_reward
        info["food_quality_reward"] = food_quality_reward
        info["food_variety_reward"] = food_variety_reward
        info["food_budget_reward"] = food_budget_reward
        info["hotel_quality_reward"] = hotel_quality_reward if hotel_recommendation else 0
        info["hotel_budget_reward"] = hotel_budget_reward if hotel_recommendation else 0
        info["activity_quality_reward"] = activity_quality_reward
        info["activity_variety_reward"] = activity_variety_reward
        info["activity_budget_reward"] = activity_budget_reward
        
        # Extra bonus for high overall budget utilization
        utilization_bonus = 0
        if budget_utilization > 0.85:
            utilization_bonus = 2.0
        elif budget_utilization > 0.7:
            utilization_bonus = 1.0
        
        # Scale and assign agent-specific rewards with utilization bonus
        rewards["central_reward"] = central_reward + utilization_bonus
        rewards["food_reward"] = food_reward + utilization_bonus * 0.5
        rewards["hotel_reward"] = hotel_reward + utilization_bonus * 0.5
        rewards["activity_reward"] = activity_reward + utilization_bonus * 0.5
        
        # Remember successful allocations for the central agent if results are good
        if hotel_recommendation is not None and budget_utilization > 0.7:
            # Use this method if it exists in the central agent
            if hasattr(central_agent, 'remember_successful_allocation'):
                central_agent.remember_successful_allocation(
                    state_idx=self.to_state_index(budget, days),
                    action=allocation_action,
                    reward=central_reward
                )
        
        # Calculate global reward as weighted sum of agent-specific rewards
        # This is useful for tracking overall performance
        rewards["global_reward"] = (
            0.4 * central_reward + 
            0.2 * food_reward + 
            0.2 * hotel_reward + 
            0.2 * activity_reward
        ) + utilization_bonus * 0.5
        
        # Episode ends after one step
        done = True
        
        return None, rewards, done, info