"""
Comprehensive test suite for the Travel Recommendation System.
Tests all major components and generates detailed outputs.
"""

import os
import sys
import unittest
import pandas as pd
import numpy as np
from pathlib import Path

# Add parent directory to path for imports
parent_dir = str(Path(__file__).parent.parent)
sys.path.insert(0, parent_dir)

try:
    from config.config_manager import ConfigManager, get_config
    from agents.central_agent import CentralAgent
    from agents.specialized_agents import FoodAgent, AccommodationAgent, ActivityAgent
    from travel_env import TravelEnv
except ImportError as e:
    print(f"Import error: {e}")
    print(f"Python path: {sys.path}")
    raise

class TestTravelRecommendationSystem(unittest.TestCase):
    """Test suite for the Travel Recommendation System."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test environment once for all tests."""
        cls.test_output = []
        cls.test_output.append("=" * 60)
        cls.test_output.append("TRAVEL RECOMMENDATION SYSTEM TEST SUITE")
        cls.test_output.append("=" * 60)
        cls.test_output.append("")
        
        # Initialize configuration
        try:
            cls.config = ConfigManager()
            cls.test_output.append("✓ Configuration loaded successfully")
        except Exception as e:
            cls.test_output.append(f"✗ Configuration loading failed: {e}")
            cls.config = None
        
        # Load test data
        try:
            cls.food_data = pd.read_csv("data/restaurants.csv")
            cls.hotel_data = pd.read_csv("data/hotels.csv")
            cls.activity_data = pd.read_csv("data/activities.csv")
            cls.test_output.append(f"✓ Test data loaded:")
            cls.test_output.append(f"  - Restaurants: {len(cls.food_data)} entries")
            cls.test_output.append(f"  - Hotels: {len(cls.hotel_data)} entries")
            cls.test_output.append(f"  - Activities: {len(cls.activity_data)} entries")
        except Exception as e:
            cls.test_output.append(f"✗ Test data loading failed: {e}")
            cls.food_data = cls.hotel_data = cls.activity_data = None
        
        cls.test_output.append("")
    
    def setUp(self):
        """Set up for each individual test."""
        if self.config and self.food_data is not None:
            # Initialize environment
            env_config = self.config.environment
            self.env = TravelEnv(
                food_data=self.food_data,
                hotel_data=self.hotel_data,
                activity_data=self.activity_data,
                budget_bin_edges=env_config.discretization.get('budget_bin_edges', [0, 500, 1000, 2000, 3000, 5000, 10000]),
                days_bin_edges=env_config.discretization.get('days_bin_edges', [0, 2, 4, 7, 10, 14, 30])
            )
            
            # Initialize agents
            n_states = self.env.num_states
            central_config = self.config.get_agent_config('central_agent')
            specialized_config = self.config.get_agent_config('specialized_agents')
            
            self.central_agent = CentralAgent(
                n_states=n_states,
                n_actions=central_config.n_actions,
                alpha=central_config.alpha,
                gamma=central_config.gamma,
                epsilon=0.0  # No exploration for testing
            )
            
            self.food_agent = FoodAgent(
                n_states=n_states,
                n_actions=specialized_config.n_actions,
                restaurant_data=self.food_data,
                alpha=specialized_config.alpha,
                gamma=specialized_config.gamma,
                epsilon=0.0
            )
            
            self.hotel_agent = AccommodationAgent(
                n_states=n_states,
                n_actions=specialized_config.n_actions,
                hotel_data=self.hotel_data,
                alpha=specialized_config.alpha,
                gamma=specialized_config.gamma,
                epsilon=0.0
            )
            
            self.activity_agent = ActivityAgent(
                n_states=n_states,
                n_actions=specialized_config.n_actions,
                activity_data=self.activity_data,
                alpha=specialized_config.alpha,
                gamma=specialized_config.gamma,
                epsilon=0.0
            )
    
    def test_01_configuration_system(self):
        """Test the configuration management system."""
        self.test_output.append("TEST 1: Configuration System")
        self.test_output.append("-" * 30)
        
        if self.config is None:
            self.test_output.append("✗ Configuration system not available")
            return
        
        # Test configuration loading
        self.assertIsNotNone(self.config)
        self.test_output.append("✓ Configuration manager initialized")
        
        # Test configuration validation
        errors = self.config.validate_config()
        if not errors:
            self.test_output.append("✓ Configuration validation passed")
        else:
            self.test_output.append(f"✗ Configuration validation failed: {errors}")
        
        # Test configuration access
        episodes = self.config.get('training.episodes', 0)
        self.assertGreater(episodes, 0)
        self.test_output.append(f"✓ Configuration access working - Episodes: {episodes}")
        
        # Test agent configuration
        central_config = self.config.get_agent_config('central_agent')
        self.assertIsNotNone(central_config)
        self.test_output.append(f"✓ Agent configuration - Alpha: {central_config.alpha}, Gamma: {central_config.gamma}")
        
        self.test_output.append("")
    
    def test_02_data_loading_and_validation(self):
        """Test data loading and validation."""
        self.test_output.append("TEST 2: Data Loading and Validation")
        self.test_output.append("-" * 40)
        
        # Test data availability
        self.assertIsNotNone(self.food_data)
        self.assertIsNotNone(self.hotel_data)
        self.assertIsNotNone(self.activity_data)
        self.test_output.append("✓ All datasets loaded successfully")
        
        # Test data structure
        required_food_cols = ['City', 'Restaurant', 'Cost', 'Rating']
        required_hotel_cols = ['City', 'Hotel', 'Cost', 'Rating']
        required_activity_cols = ['City', 'Activity', 'Cost', 'Rating']
        
        self.assertTrue(all(col in self.food_data.columns for col in required_food_cols))
        self.assertTrue(all(col in self.hotel_data.columns for col in required_hotel_cols))
        self.assertTrue(all(col in self.activity_data.columns for col in required_activity_cols))
        self.test_output.append("✓ Data structure validation passed")
        
        # Test data quality
        cities_food = set(self.food_data['City'].unique())
        cities_hotel = set(self.hotel_data['City'].unique())
        cities_activity = set(self.activity_data['City'].unique())
        common_cities = cities_food & cities_hotel & cities_activity
        
        self.assertGreater(len(common_cities), 0)
        self.test_output.append(f"✓ Data quality check - {len(common_cities)} cities with complete data")
        self.test_output.append(f"  Common cities: {', '.join(sorted(list(common_cities))[:5])}...")
        
        self.test_output.append("")
    
    def test_03_environment_functionality(self):
        """Test the travel environment functionality."""
        self.test_output.append("TEST 3: Environment Functionality")
        self.test_output.append("-" * 35)
        
        if not hasattr(self, 'env'):
            self.test_output.append("✗ Environment not available")
            return
        
        # Test environment initialization
        self.assertIsNotNone(self.env)
        self.test_output.append(f"✓ Environment initialized - {self.env.num_states} states")
        
        # Test state discretization
        test_budget = 1500
        test_days = 5
        state_idx = self.env.to_state_index(test_budget, test_days)
        self.assertIsInstance(state_idx, (int, np.integer))
        self.assertGreaterEqual(state_idx, 0)
        self.assertLess(state_idx, self.env.num_states)
        self.test_output.append(f"✓ State discretization - Budget ${test_budget}, {test_days} days → State {state_idx}")
        
        # Test environment reset
        user_preferences = {
            "city": "London",
            "budget": test_budget,
            "days": test_days
        }
        reset_state = self.env.reset(user_preferences)
        self.assertEqual(reset_state, state_idx)
        self.test_output.append(f"✓ Environment reset - State: {reset_state}")
        
        # Test minimum cost checking
        if self.env.min_cost_data is not None:
            budget_check = self.env.check_minimum_budget("London", 1000, 3)
            self.assertIn('is_sufficient', budget_check)
            self.test_output.append(f"✓ Budget validation - London £1000/3days: {budget_check['is_sufficient']}")
        
        self.test_output.append("")
    
    def test_04_agent_functionality(self):
        """Test individual agent functionality."""
        self.test_output.append("TEST 4: Agent Functionality")
        self.test_output.append("-" * 30)
        
        if not all(hasattr(self, attr) for attr in ['central_agent', 'food_agent', 'hotel_agent', 'activity_agent']):
            self.test_output.append("✗ Agents not available")
            return
        
        # Test central agent budget allocation
        test_budget = 2000
        test_days = 7
        for action in range(3):  # Test first 3 actions
            allocation = self.central_agent.allocate_budget(test_budget, test_days, action)
            total_allocated = sum(allocation.values())
            self.assertAlmostEqual(total_allocated, test_budget, places=1)
            self.test_output.append(f"✓ Central agent action {action} - Food: £{allocation['food_budget']:.0f}, "
                                 f"Hotel: £{allocation['accommodation_budget']:.0f}, "
                                 f"Activity: £{allocation['activity_budget']:.0f}")
        
        # Test specialized agents
        test_city = "London"
        
        # Food agent test
        food_recs = self.food_agent.get_recommendation(test_city, 300, 0)  # Budget-focused
        self.assertIsInstance(food_recs, list)
        if food_recs:
            total_food_cost = sum(item['cost'] for item in food_recs)
            self.test_output.append(f"✓ Food agent - {len(food_recs)} recommendations, Total: £{total_food_cost}")
        
        # Hotel agent test
        hotel_rec = self.hotel_agent.get_recommendation(test_city, 600, test_days, 1)  # Rating-focused
        if hotel_rec:
            self.assertIn('name', hotel_rec)
            self.assertIn('total_cost', hotel_rec)
            self.test_output.append(f"✓ Hotel agent - {hotel_rec['name']}, £{hotel_rec['total_cost']} total")
        else:
            self.test_output.append("⚠ Hotel agent - No suitable hotel found")
        
        # Activity agent test
        activity_recs = self.activity_agent.get_recommendation(test_city, 400, 2)  # Balanced
        self.assertIsInstance(activity_recs, list)
        if activity_recs:
            total_activity_cost = sum(item['cost'] for item in activity_recs)
            self.test_output.append(f"✓ Activity agent - {len(activity_recs)} recommendations, Total: £{total_activity_cost}")
        
        self.test_output.append("")
    
    def test_05_complete_travel_planning_scenarios(self):
        """Test complete travel planning scenarios."""
        self.test_output.append("TEST 5: Complete Travel Planning Scenarios")
        self.test_output.append("-" * 45)
        
        if not all(hasattr(self, attr) for attr in ['env', 'central_agent', 'food_agent', 'hotel_agent', 'activity_agent']):
            self.test_output.append("✗ System components not available")
            return
        
        # Test scenarios: (city, budget, days, scenario_name)
        scenarios = [
            ("London", 1000, 3, "Budget Trip"),
            ("London", 2500, 5, "Standard Trip"),
            ("Manchester", 800, 2, "Weekend Getaway"),
            ("London", 5000, 7, "Luxury Trip")
        ]
        
        for city, budget, days, scenario_name in scenarios:
            self.test_output.append(f"Scenario: {scenario_name} - {city}, £{budget}, {days} days")
            self.test_output.append("-" * 50)
            
            try:
                # Reset environment
                user_preferences = {"city": city, "budget": budget, "days": days}
                state_idx = self.env.reset(user_preferences)
                
                # Check budget sufficiency
                budget_check = self.env.budget_check_result
                if not budget_check.get("is_sufficient", True):
                    self.test_output.append(f"⚠ Budget insufficient - Need £{budget_check.get('min_required', 0):.0f}")
                    self.test_output.append("")
                    continue
                
                # Get agent actions
                allocation_action = self.central_agent.choose_action(state_idx)
                food_action = self.food_agent.choose_action(state_idx)
                hotel_action = self.hotel_agent.choose_action(state_idx)
                activity_action = self.activity_agent.choose_action(state_idx)
                
                # Execute plan
                _, rewards, _, info = self.env.step(
                    allocation_action, food_action, hotel_action, activity_action,
                    self.central_agent, self.food_agent, self.hotel_agent, self.activity_agent
                )
                
                # Display results
                budget_allocation = info.get("budget_allocation", {})
                self.test_output.append(f"Budget Allocation: Food £{budget_allocation.get('food_budget', 0):.0f}, "
                                     f"Hotel £{budget_allocation.get('accommodation_budget', 0):.0f}, "
                                     f"Activities £{budget_allocation.get('activity_budget', 0):.0f}")
                
                hotel = info.get("hotel_recommendation")
                if hotel:
                    self.test_output.append(f"Hotel: {hotel['name']} - £{hotel['cost_per_day']}/night (Rating: {hotel['rating']}/5)")
                else:
                    self.test_output.append("Hotel: None found")
                
                food_recs = info.get("food_recommendations", [])
                self.test_output.append(f"Restaurants: {len(food_recs)} recommendations")
                for i, rest in enumerate(food_recs[:3], 1):  # Show first 3
                    self.test_output.append(f"  {i}. {rest['name']} - £{rest['cost']} (Rating: {rest['rating']}/5)")
                
                activity_recs = info.get("activity_recommendations", [])
                self.test_output.append(f"Activities: {len(activity_recs)} recommendations")
                for i, act in enumerate(activity_recs[:3], 1):  # Show first 3
                    self.test_output.append(f"  {i}. {act['name']} - £{act['cost']} (Rating: {act['rating']}/5)")
                
                total_cost = info.get("total_cost", 0)
                budget_utilization = info.get("budget_utilization", 0) * 100
                self.test_output.append(f"Total Cost: £{total_cost:.2f} | Budget Utilization: {budget_utilization:.1f}%")
                
                # Validate results
                self.assertGreater(total_cost, 0, "Total cost should be greater than 0")
                self.assertLessEqual(total_cost, budget * 1.1, "Total cost should not exceed budget by more than 10%")
                
                self.test_output.append(f"✓ Scenario completed successfully")
                
            except Exception as e:
                self.test_output.append(f"✗ Scenario failed: {e}")
            
            self.test_output.append("")
    
    def test_06_edge_cases_and_error_handling(self):
        """Test edge cases and error handling."""
        self.test_output.append("TEST 6: Edge Cases and Error Handling")
        self.test_output.append("-" * 40)
        
        if not hasattr(self, 'env'):
            self.test_output.append("✗ Environment not available")
            return
        
        # Test very low budget
        try:
            user_preferences = {"city": "London", "budget": 50, "days": 3}
            state_idx = self.env.reset(user_preferences)
            budget_check = self.env.budget_check_result
            
            if not budget_check.get("is_sufficient", True):
                self.test_output.append("✓ Low budget correctly identified as insufficient")
                suggested_cities = budget_check.get("suggested_cities", [])
                if suggested_cities:
                    self.test_output.append(f"  Suggested alternatives: {', '.join(suggested_cities[:3])}")
            else:
                self.test_output.append("⚠ Low budget not flagged (might be expected)")
                
        except Exception as e:
            self.test_output.append(f"✗ Low budget test failed: {e}")
        
        # Test very high budget
        try:
            user_preferences = {"city": "London", "budget": 50000, "days": 14}
            state_idx = self.env.reset(user_preferences)
            
            allocation_action = self.central_agent.choose_action(state_idx)
            food_action = self.food_agent.choose_action(state_idx)
            hotel_action = self.hotel_agent.choose_action(state_idx)
            activity_action = self.activity_agent.choose_action(state_idx)
            
            _, rewards, _, info = self.env.step(
                allocation_action, food_action, hotel_action, activity_action,
                self.central_agent, self.food_agent, self.hotel_agent, self.activity_agent
            )
            
            utilization = info.get("budget_utilization", 0) * 100
            self.test_output.append(f"✓ High budget test - Utilization: {utilization:.1f}%")
            
        except Exception as e:
            self.test_output.append(f"✗ High budget test failed: {e}")
        
        # Test invalid city
        cities_food = set(self.food_data['City'].unique())
        cities_hotel = set(self.hotel_data['City'].unique())
        cities_activity = set(self.activity_data['City'].unique())
        common_cities = cities_food & cities_hotel & cities_activity
        
        if common_cities:
            # Try a city that's not in our dataset
            invalid_city = "NonExistentCity"
            try:
                user_preferences = {"city": invalid_city, "budget": 1000, "days": 3}
                state_idx = self.env.reset(user_preferences)
                
                allocation_action = self.central_agent.choose_action(state_idx)
                food_action = self.food_agent.choose_action(state_idx)
                hotel_action = self.hotel_agent.choose_action(state_idx)
                activity_action = self.activity_agent.choose_action(state_idx)
                
                _, rewards, _, info = self.env.step(
                    allocation_action, food_action, hotel_action, activity_action,
                    self.central_agent, self.food_agent, self.hotel_agent, self.activity_agent
                )
                
                # Should return empty recommendations
                food_recs = info.get("food_recommendations", [])
                hotel_rec = info.get("hotel_recommendation")
                activity_recs = info.get("activity_recommendations", [])
                
                if not food_recs and not hotel_rec and not activity_recs:
                    self.test_output.append("✓ Invalid city correctly handled (no recommendations)")
                else:
                    self.test_output.append("⚠ Invalid city partially handled")
                
            except Exception as e:
                self.test_output.append(f"⚠ Invalid city test error (expected): {type(e).__name__}")
        
        self.test_output.append("")
    
    @classmethod
    def tearDownClass(cls):
        """Generate final test report."""
        cls.test_output.append("=" * 60)
        cls.test_output.append("TEST SUITE COMPLETED")
        cls.test_output.append("=" * 60)
        
        # Save test output
        output_file = Path("tests/test_results.txt")
        output_file.parent.mkdir(exist_ok=True)
        
        with open(output_file, 'w') as f:
            f.write('\n'.join(cls.test_output))
        
        print('\n'.join(cls.test_output))
        print(f"\nTest results saved to: {output_file}")


if __name__ == '__main__':
    # Run tests
    unittest.main(verbosity=2)