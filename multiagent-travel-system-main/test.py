import os
import pickle
import pandas as pd
import numpy as np
from dotenv import load_dotenv

# Import agents
from agents.central_agent import CentralAgent
from agents.specialized_agents import FoodAgent, AccommodationAgent, ActivityAgent

# Import environment
from travel_env import TravelEnv

# Import LangChain components
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

def load_trained_agents(model_dir="trained_models"):
    """
    Load trained agent Q-tables from saved models.
    
    Args:
        model_dir: Directory containing the saved models
        
    Returns:
        Tuple of (env, central_agent, food_agent, hotel_agent, activity_agent)
    """
    # Check if models exist
    if not os.path.exists(model_dir):
        raise FileNotFoundError(f"Model directory '{model_dir}' not found. Train the model first.")
    
    required_models = [
        "central_agent.pkl",
        "food_agent.pkl",
        "hotel_agent.pkl",
        "activity_agent.pkl"
    ]
    
    for model_file in required_models:
        if not os.path.exists(os.path.join(model_dir, model_file)):
            raise FileNotFoundError(f"Model file '{model_file}' not found in {model_dir}. Train the model first.")
    
    # Load datasets for each agent
    food_data = pd.read_csv("data/restaurants.csv")
    hotel_data = pd.read_csv("data/hotels.csv")
    activity_data = pd.read_csv("data/activities.csv")
    
    print(f"Loaded food data with {len(food_data)} restaurants")
    print(f"Loaded hotel data with {len(hotel_data)} hotels")
    print(f"Loaded activity data with {len(activity_data)} activities")
    
    # Check if minimum cost data exists
    min_cost_data_path = "data/UK_Min_Cost_Per_Day.csv"
    if os.path.exists(min_cost_data_path):
        print(f"Found minimum cost data at {min_cost_data_path}")
    else:
        print(f"Warning: Minimum cost data not found at {min_cost_data_path}")
        print("Budget validation will not be performed.")

    # Define bin edges for discretization
    budget_bin_edges = [0, 500, 1000, 2000, 3000, 5000, 10000]
    days_bin_edges = [0, 2, 4, 7, 10, 14, 30]
    
    # Initialize the travel environment
    env = TravelEnv(
        food_data=food_data,
        hotel_data=hotel_data,
        activity_data=activity_data,
        budget_bin_edges=budget_bin_edges,
        days_bin_edges=days_bin_edges,
        min_cost_data_path=min_cost_data_path
    )
    
    # Compute total number of discrete states and actions
    n_states = env.num_states  # Number of state combinations
    n_allocation_actions = 12   # Different budget allocation strategies - now 12 instead of 8
    n_food_actions = 3         # Different food recommendation strategies
    n_hotel_actions = 3        # Different hotel recommendation strategies
    n_activity_actions = 3     # Different activity recommendation strategies
    
    # Create agents
    central_agent = CentralAgent(
        n_states=n_states,
        n_actions=n_allocation_actions,
        alpha=0.05,
        gamma=0.8,
        epsilon=0.0  # Set epsilon to 0 for testing (no exploration)
    )
    
    food_agent = FoodAgent(
        n_states=n_states,
        n_actions=n_food_actions,
        restaurant_data=food_data,
        alpha=0.05,
        gamma=0.8,
        epsilon=0.0
    )
    
    hotel_agent = AccommodationAgent(
        n_states=n_states,
        n_actions=n_hotel_actions,
        hotel_data=hotel_data,
        alpha=0.05,
        gamma=0.8,
        epsilon=0.0
    )
    
    activity_agent = ActivityAgent(
        n_states=n_states,
        n_actions=n_activity_actions,
        activity_data=activity_data,
        alpha=0.05,
        gamma=0.8,
        epsilon=0.0
    )
    
    # Load Q-tables from saved models
    with open(os.path.join(model_dir, "central_agent.pkl"), "rb") as f:
        central_agent.q_table = pickle.load(f)
    
    with open(os.path.join(model_dir, "food_agent.pkl"), "rb") as f:
        food_agent.q_table = pickle.load(f)
    
    with open(os.path.join(model_dir, "hotel_agent.pkl"), "rb") as f:
        hotel_agent.q_table = pickle.load(f)
    
    with open(os.path.join(model_dir, "activity_agent.pkl"), "rb") as f:
        activity_agent.q_table = pickle.load(f)
    
    # Load best allocations if available
    best_allocations_path = os.path.join(model_dir, "best_allocations.pkl")
    if os.path.exists(best_allocations_path):
        try:
            with open(best_allocations_path, "rb") as f:
                central_agent.best_allocations = pickle.load(f)
            print("Loaded best allocation strategies.")
        except Exception as e:
            print(f"Note: Could not load best allocations: {e}")
    
    print("Loaded trained models successfully!")
    
    return env, central_agent, food_agent, hotel_agent, activity_agent


def setup_llm():
    """Set up LangChain LLM components for generating natural language recommendations."""
    # Load environment variables (including OPENAI_API_KEY)
    load_dotenv()
    
    if not os.getenv("OPENAI_API_KEY"):
        print("WARNING: OPENAI_API_KEY is not set. LLM features will not work.")
        return None
    
    try:
        prompt_template = PromptTemplate(
            input_variables=[
                "city", "budget", "days", "total_cost",
                "hotel_name", "hotel_cost", "hotel_rating",
                "food_options", "activity_options"
            ],
            template=(
                "You are a travel planner assistant. Generate a concise, personalized travel itinerary based on the following:\n\n"
                "Destination: {city}\n"
                "Duration: {days} days\n"
                "Total Budget: ${budget}\n"
                "Total Cost: ${total_cost}\n\n"
                "Accommodation:\n"
                "{hotel_name} - ${hotel_cost}/night, Rating: {hotel_rating}/5\n\n"
                "Recommended Restaurants:\n"
                "{food_options}\n\n"
                "Recommended Activities:\n"
                "{activity_options}\n\n"
                "Provide a friendly, enthusiastic summary of this travel plan, highlighting the best aspects of the recommendations.\n"
                "Include a brief note about the weather to expect in {city} for this time of year if relevant.\n"
                "Keep your response under 200 words."
            )
        )
        
        llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.7)
        chain = LLMChain(llm=llm, prompt=prompt_template)
        return chain
    except Exception as e:
        print(f"Error setting up LLM: {e}")
        return None


def generate_insufficient_budget_warning(city, budget, days, budget_check, llm_chain=None):
    """
    Generate a warning message for insufficient budget based on minimum cost data.
    
    Args:
        city: Destination city
        budget: Total budget
        days: Number of days
        budget_check: Budget check result from environment
        llm_chain: Optional LangChain LLM chain for natural language descriptions
    """
    min_required = budget_check.get("min_required", 0)
    min_per_day = budget_check.get("min_per_day", 0)
    min_costs = budget_check.get("min_costs", {})
    suggested_cities = budget_check.get("suggested_cities", [])
    
    print("\n" + "!"*50)
    print(f"BUDGET WARNING: The budget is insufficient for {city}")
    print(f"Minimum required: ${min_required:.2f} (${min_per_day:.2f} per day)")
    print(f"Your budget: ${budget:.2f} (${budget/days:.2f} per day)")
    print(f"Shortfall: ${min_required - budget:.2f}")
    
    # Show detailed breakdown of minimum costs
    if min_costs:
        print("\nMinimum cost breakdown per day:")
        print(f"- Hotel: ${min_costs.get('min_hotel_cost', 0):.2f}")
        print(f"- Restaurants: ${min_costs.get('min_restaurant_cost', 0):.2f}")
        print(f"- Activities: ${min_costs.get('min_activity_cost', 0):.2f}")
    
    if suggested_cities:
        print("\nSuggested cities within your budget:")
        for i, sugg_city in enumerate(suggested_cities[:5], 1):
            print(f"{i}. {sugg_city}")
        if len(suggested_cities) > 5:
            print(f"...and {len(suggested_cities) - 5} more")
    
    print("!"*50)
    
    # Generate LLM warning if available
    if llm_chain is not None:
        try:
            # Format suggested cities text
            suggested_cities_text = "No alternative cities found within your budget."
            if suggested_cities:
                if len(suggested_cities) > 5:
                    suggested_cities_text = f"Consider these alternatives: {', '.join(suggested_cities[:5])} and {len(suggested_cities) - 5} more cities."
                else:
                    suggested_cities_text = f"Consider these alternatives: {', '.join(suggested_cities)}."
            
            # Create a prompt for LLM
            prompt_template = (
                "You are a travel planner assistant. The user has provided a budget that is too low for their destination. "
                "Provide a polite and helpful response explaining that their budget is insufficient.\n\n"
                f"Destination: {city}\n"
                f"Budget: ${budget}\n"
                f"Duration: {days} days\n"
                f"Minimum budget required: ${min_required} (${min_per_day} per day)\n"
                f"Suggested alternatives: {suggested_cities_text}\n\n"
                "Your response:"
            )
            
            # Generate recommendation
            result = llm_chain.invoke({"text": prompt_template})
            
            # Print the recommendation
            print("\n=== Travel Advisor Message ===")
            print(result.get("text", "Budget is insufficient for this trip. Please consider increasing your budget or choosing a different destination."))
            print("=============================\n")
            
        except Exception as e:
            print(f"Error generating budget warning: {e}")


def generate_no_hotel_warning(city, budget, days, min_hotel_cost, llm_chain=None):
    """
    Generate a warning message when no suitable hotel could be found.
    
    Args:
        city: Destination city
        budget: Total budget
        days: Number of days
        min_hotel_cost: Minimum hotel cost for the stay
        llm_chain: Optional LangChain LLM chain for natural language descriptions
    """
    print("\n" + "!"*50)
    print(f"ACCOMMODATION WARNING: No suitable hotel found in {city}")
    
    # Handle the case where min_hotel_cost might be 0 (when UK_Min_Cost_Per_Day.csv is not available)
    if min_hotel_cost > 0:
        min_daily_cost = min_hotel_cost / days
        print(f"Minimum hotel cost: ${min_hotel_cost:.2f} (${min_daily_cost:.2f} per night)")
        print(f"Accommodation budget allocated: ${budget:.2f} (${budget/days:.2f} per night)")
        print(f"Shortfall: ${min_hotel_cost - budget:.2f}")
        
        # Calculate days recommendation only if min_hotel_cost > 0
        days_recommendation = max(1, int(budget / (min_hotel_cost / days))) if min_hotel_cost > 0 else 1
    else:
        # If we don't have minimum cost data, provide a more generic message
        print(f"Accommodation budget allocated: ${budget:.2f} (${budget/days:.2f} per night)")
        print("Hotel cost information is not available.")
        days_recommendation = 1  # Default value
    
    print("\nRecommendations:")
    if min_hotel_cost > 0:
        print(f"1. Increase your accommodation budget to at least ${min_hotel_cost:.2f}")
        print(f"2. Reduce your stay from {days} to {days_recommendation} days")
    else:
        print("1. Increase your accommodation budget")
        print("2. Consider a shorter stay")
    print(f"3. Consider alternative accommodation options like hostels or rentals")
    print(f"4. Look for accommodations in nearby areas with lower costs")
    
    print("!"*50)
    
    # Generate LLM warning if available
    if llm_chain is not None:
        try:
            # Create a prompt for LLM
            prompt_template = (
                "You are a travel planner assistant. The user's budget is insufficient for hotel accommodations at their destination. "
                "Provide a polite and helpful response explaining the issue and providing recommendations.\n\n"
                f"Destination: {city}\n"
                f"Budget: ${budget}\n"
                f"Duration: {days} days\n"
            )
            
            # Add minimum hotel cost information if available
            if min_hotel_cost > 0:
                prompt_template += f"Minimum hotel cost: ${min_hotel_cost} (${min_hotel_cost/days:.2f} per night)\n\n"
                prompt_template += "Include these recommendations:\n"
                prompt_template += f"1. Increase accommodation budget to at least ${min_hotel_cost:.2f}\n"
                prompt_template += f"2. Reduce stay from {days} to {days_recommendation} days\n"
            else:
                prompt_template += "\nInclude these recommendations:\n"
                prompt_template += "1. Increase accommodation budget\n"
                prompt_template += "2. Consider a shorter stay\n"
            
            prompt_template += (
                "3. Consider alternative accommodation options\n"
                "4. Look for accommodations in nearby areas\n\n"
                "Your response:"
            )
            
            # Generate recommendation
            result = llm_chain.invoke({"text": prompt_template})
            
            # Print the recommendation
            print("\n=== Travel Advisor Message ===")
            print(result.get("text", "Unable to find suitable accommodation for your trip. Please consider increasing your budget or exploring alternative options."))
            print("=============================\n")
            
        except Exception as e:
            print(f"Error generating hotel warning: {e}")


def generate_travel_plan(city, budget, days, env, central_agent, food_agent, hotel_agent, activity_agent, llm_chain=None):
    """
    Generate a travel plan for the given parameters.
    
    Args:
        city: Destination city
        budget: Total budget
        days: Number of days
        env: Travel environment
        central_agent: Trained central agent
        food_agent: Trained food agent
        hotel_agent: Trained hotel agent
        activity_agent: Trained activity agent
        llm_chain: Optional LangChain LLM chain for natural language descriptions
        
    Returns:
        dict: Generated travel plan
    """
    # Create user preferences
    user_preferences = {
        "city": city,
        "budget": budget,
        "days": days
    }
    
    # Reset environment with user preferences
    state_idx = env.reset(user_preferences)
    
    # Check if budget is sufficient based on minimum cost data
    budget_check = env.budget_check_result
    if not budget_check.get("is_sufficient", True):
        generate_insufficient_budget_warning(city, budget, days, budget_check, llm_chain)
        return None
    
    # Get actions from trained agents
    allocation_action = central_agent.choose_action(state_idx)
    food_action = food_agent.choose_action(state_idx)
    hotel_action = hotel_agent.choose_action(state_idx)
    activity_action = activity_agent.choose_action(state_idx)
    
    print(f"Selected actions: Allocation={allocation_action}, Food={food_action}, Hotel={hotel_action}, Activity={activity_action}")
    
    # Generate recommendation
    _, agent_rewards, _, info = env.step(
        allocation_action,
        food_action,
        hotel_action,
        activity_action,
        central_agent,
        food_agent,
        hotel_agent,
        activity_agent
    )
    
    # Print agent-specific rewards for analysis
    print("\nAgent Rewards:")
    print(f"Central Agent: {agent_rewards['central_reward']:.2f}")
    print(f"Food Agent: {agent_rewards['food_reward']:.2f}")
    print(f"Hotel Agent: {agent_rewards['hotel_reward']:.2f}")
    print(f"Activity Agent: {agent_rewards['activity_reward']:.2f}")
    print(f"Global Reward: {agent_rewards['global_reward']:.2f}")
    
    # Check if a hotel was found
    hotel = info.get("hotel_recommendation", {})
    if hotel is None:
        # Get minimum hotel cost from info if available
        min_hotel_cost = info.get("min_hotel_cost", 0)
        
        # Calculate the accommodation budget that was used
        accommodation_budget = info.get("budget_allocation", {}).get("accommodation_budget", 0)
        
        # Generate warning about no suitable hotel
        generate_no_hotel_warning(city, accommodation_budget, days, min_hotel_cost, llm_chain)
        
        # We'll still print the rest of the plan, but warn that it's incomplete
        print("\nWARNING: The travel plan is incomplete due to lack of suitable accommodation.")
    
    # Print raw recommendation data
    print("\n" + "="*50)
    print(f"TRAVEL PLAN FOR: {city.upper()}")
    print("="*50)
    print(f"Budget: ${budget}")
    print(f"Duration: {days} days")
    
    # Print reallocation info if performed
    if info.get("reallocation_performed", False):
        original = info.get("original_allocation", {})
        new = info.get("budget_allocation", {})
        print("\n*** Budget Reallocation Performed ***")
        print("Original allocation:")
        print(f"- Food: ${original.get('food_budget', 0):.2f}")
        print(f"- Accommodation: ${original.get('accommodation_budget', 0):.2f}")
        print(f"- Activities: ${original.get('activity_budget', 0):.2f}")
        print("New allocation:")
        print(f"- Food: ${new.get('food_budget', 0):.2f}")
        print(f"- Accommodation: ${new.get('accommodation_budget', 0):.2f}")
        print(f"- Activities: ${new.get('activity_budget', 0):.2f}")
    
    # Budget redistribution info if performed
    if info.get("budget_redistribution_performed", False):
        print("\n*** Final Budget Redistribution Performed ***")
        print("Additional recommendations added to maximize budget utilization")
    
    # Print budget allocation
    budget_allocation = info.get("budget_allocation", {})
    print("\nBudget Allocation:")
    print(f"Food: ${budget_allocation.get('food_budget', 0):.2f}")
    print(f"Accommodation: ${budget_allocation.get('accommodation_budget', 0):.2f}")
    print(f"Activities: ${budget_allocation.get('activity_budget', 0):.2f}")
    
    # Hotel recommendation
    if hotel:
        print(f"\nHotel: {hotel.get('name')} - ${hotel.get('cost_per_day')}/night (Rating: {hotel.get('rating')}/5)")
    else:
        print("\nNo suitable hotel found.")
    
    # Restaurant recommendations
    print("\nRestaurants:")
    for i, restaurant in enumerate(info.get("food_recommendations", []), 1):
        print(f"{i}. {restaurant.get('name')} - ${restaurant.get('cost')} (Rating: {restaurant.get('rating')}/5)")
    
    # Activity recommendations
    print("\nActivities:")
    for i, activity in enumerate(info.get("activity_recommendations", []), 1):
        print(f"{i}. {activity.get('name')} - ${activity.get('cost')} (Rating: {activity.get('rating')}/5)")
    
    # Total cost and budget utilization analysis
    total_cost = info.get('total_cost', 0)
    budget_utilization = info.get('budget_utilization', 0)
    
    print(f"\nTotal Cost: ${total_cost:.2f}")
    print(f"Budget Utilization: {budget_utilization * 100:.1f}%")
    
    # Add detailed category-specific budget utilization
    budget_allocation = info.get("budget_allocation", {})
    food_cost = sum(item.get("cost", 0) for item in info.get("food_recommendations", []))
    hotel_cost = hotel.get("total_cost", 0) if hotel else 0
    activity_cost = sum(item.get("cost", 0) for item in info.get("activity_recommendations", []))
    
    food_budget = budget_allocation.get("food_budget", 0)
    hotel_budget = budget_allocation.get("accommodation_budget", 0)
    activity_budget = budget_allocation.get("activity_budget", 0)
    
    print("\nCategory Budget Utilization:")
    print(f"Food: ${food_cost:.2f} / ${food_budget:.2f} = {(food_cost/food_budget*100 if food_budget > 0 else 0):.1f}%")
    print(f"Hotel: ${hotel_cost:.2f} / ${hotel_budget:.2f} = {(hotel_cost/hotel_budget*100 if hotel_budget > 0 else 0):.1f}%")
    print(f"Activities: ${activity_cost:.2f} / ${activity_budget:.2f} = {(activity_cost/activity_budget*100 if activity_budget > 0 else 0):.1f}%")
    
    # Generate LLM recommendation if available
    if llm_chain is not None and hotel is not None:
        try:
            # Prepare input for the LLM
            food_items = info.get("food_recommendations", [])
            activities = info.get("activity_recommendations", [])
            
            # Format inputs for the LLM
            llm_input = {
                "city": city,
                "budget": budget,
                "days": days,
                "total_cost": info.get("total_cost", 0),
                "hotel_name": hotel.get("name", "No hotel found"),
                "hotel_cost": hotel.get("cost_per_day", 0),
                "hotel_rating": hotel.get("rating", 0),
                "food_options": ", ".join([f"{item.get('name')} (${item.get('cost')}, {item.get('rating')}/5)" 
                                        for item in food_items]) if food_items else "No restaurants found",
                "activity_options": ", ".join([f"{item.get('name')} (${item.get('cost')}, {item.get('rating')}/5)" 
                                            for item in activities]) if activities else "No activities found"
            }
            
            # Generate recommendation
            result = llm_chain.invoke(llm_input)
            
            # Print the LLM-generated recommendation
            print("\n---- AI-Generated Travel Itinerary ----")
            print(result.get("text", "Failed to generate itinerary"))
            print("--------------------------------------\n")
            
        except Exception as e:
            print(f"Error generating LLM recommendation: {e}")
    
    return info


def interactive_test():
    """Interactive testing of the travel planning system."""
    try:
        # Load trained agents
        env, central_agent, food_agent, hotel_agent, activity_agent = load_trained_agents()
        
        # Set up LLM
        llm_chain = setup_llm()
        
        # Get available cities
        food_cities = set(env.food_data['City'].unique())
        hotel_cities = set(env.hotel_data['City'].unique())
        activity_cities = set(env.activity_data['City'].unique())
        available_cities = sorted(list(food_cities & hotel_cities & activity_cities))
        
        # Load minimum cost data if available
        try:
            min_cost_data = pd.read_csv("data/UK_Min_Cost_Per_Day.csv")
            min_cost_cities = set(min_cost_data['City'].unique())
            print(f"Loaded minimum cost data for {len(min_cost_cities)} cities")
            
            # Find cities that have minimum cost data
            cities_with_min_cost = sorted(list(food_cities & hotel_cities & activity_cities & min_cost_cities))
            if cities_with_min_cost:
                print(f"Cities with minimum cost data: {', '.join(cities_with_min_cost)}")
                # Prioritize cities with minimum cost data
                available_cities = cities_with_min_cost + [c for c in available_cities if c not in min_cost_cities]
        except Exception as e:
            print(f"Note: Could not load minimum cost data: {e}")
        
        # Run in loop for multiple test cases
        while True:
            print("\n" + "="*50)
            print("TRAVEL PLANNING SYSTEM")
            print("="*50)
            
            # Show available cities
            print("\nAvailable cities:")
            for i, city in enumerate(available_cities, 1):
                print(f"{i}. {city}")
            
            try:
                # Get user input
                city_idx = int(input("\nEnter city number (or 0 to quit): "))
                if city_idx == 0:
                    print("Goodbye!")
                    break
                
                if city_idx < 1 or city_idx > len(available_cities):
                    print("Invalid city number. Please try again.")
                    continue
                
                city = available_cities[city_idx - 1]
                
                budget = float(input(f"Enter budget for {city} ($): "))
                days = int(input(f"Enter number of days for {city}: "))
                
                # Generate travel plan
                generate_travel_plan(
                    city=city,
                    budget=budget,
                    days=days,
                    env=env,
                    central_agent=central_agent,
                    food_agent=food_agent,
                    hotel_agent=hotel_agent,
                    activity_agent=activity_agent,
                    llm_chain=llm_chain
                )
                
            except ValueError:
                print("Please enter valid numbers.")
            except KeyboardInterrupt:
                print("\nExiting...")
                break
    
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    interactive_test()