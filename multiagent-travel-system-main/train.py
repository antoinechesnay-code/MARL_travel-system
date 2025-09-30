import pickle
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Any, Tuple
import os

def train_agents(
    env,
    central_agent,
    food_agent,
    hotel_agent,
    activity_agent,
    llm_chain,
    episodes: int = 100,
    cities: List[str] = None,
    budget_range: Tuple[float, float] = (500, 5000),
    days_range: Tuple[int, int] = (1, 14),
    model_dir: str = "trained_models"
):
    """
    Train all agents together using Q-learning with agent-specific rewards.
    
    Args:
        env: The travel environment
        central_agent: The central budget allocation agent
        food_agent: The food recommendation agent
        hotel_agent: The hotel recommendation agent
        activity_agent: The activity recommendation agent
        llm_chain: LangChain LLM chain for generating natural language recommendations
        episodes: Number of training episodes
        cities: List of cities to train on
        budget_range: Min and max total budget
        days_range: Min and max number of days
        model_dir: Directory to save trained models
        
    Returns:
        Dict[str, List[float]]: Rewards history for each agent
    """
    # Make directory for trained models if it doesn't exist
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
        
    # Ensure we have a list of cities to train on
    if cities is None or len(cities) == 0:
        # Extract unique cities from datasets
        food_cities = env.food_data['City'].unique()
        hotel_cities = env.hotel_data['City'].unique()
        activity_cities = env.activity_data['City'].unique()
        
        # Find common cities across all datasets
        common_cities = list(set(food_cities) & set(hotel_cities) & set(activity_cities))
        
        if len(common_cities) == 0:
            raise ValueError("No common cities found across datasets!")
        
        cities = common_cities
    
    print(f"Starting training on {len(cities)} cities with {episodes} episodes")
    print(f"Budget range: ${budget_range[0]} - ${budget_range[1]}")
    print(f"Days range: {days_range[0]} - {days_range[1]} days")
    print("-" * 50)
    
    # Initialize rewards history for each agent
    rewards_history = {
        "central_rewards": [],
        "food_rewards": [],
        "hotel_rewards": [],
        "activity_rewards": [],
        "global_rewards": []
    }
    
    # Track budget utilization statistics
    budget_utilization_history = []
    
    # Epsilon decay parameters
    initial_epsilon = 0.3
    min_epsilon = 0.05
    epsilon_decay = 0.98
    
    # Training loop
    for episode in range(episodes):
        # Calculate current epsilon for all agents with decay
        current_epsilon = max(min_epsilon, initial_epsilon * (epsilon_decay ** episode))
        central_agent.epsilon = current_epsilon
        food_agent.epsilon = current_epsilon
        hotel_agent.epsilon = current_epsilon
        activity_agent.epsilon = current_epsilon
        
        # Generate random user preferences
        user_preferences = {
            "city": random.choice(cities),
            "budget": random.uniform(budget_range[0], budget_range[1]),
            "days": random.randint(days_range[0], days_range[1])
        }
        
        # Reset environment with user preferences
        state_idx = env.reset(user_preferences)
        
        # Choose actions for each agent
        allocation_action = central_agent.choose_action(state_idx)
        food_action = food_agent.choose_action(state_idx)
        hotel_action = hotel_agent.choose_action(state_idx)
        activity_action = activity_agent.choose_action(state_idx)
        
        # Take a step in the environment - now returns agent-specific rewards
        next_state, agent_rewards, done, info = env.step(
            allocation_action, 
            food_action, 
            hotel_action, 
            activity_action,
            central_agent,
            food_agent,
            hotel_agent,
            activity_agent
        )
        
        # Extract individual agent rewards
        central_reward = agent_rewards["central_reward"]
        food_reward = agent_rewards["food_reward"]
        hotel_reward = agent_rewards["hotel_reward"]
        activity_reward = agent_rewards["activity_reward"]
        global_reward = agent_rewards["global_reward"]
        
        # Update agents with their specific rewards
        central_agent.update(state_idx, allocation_action, central_reward, state_idx, done)
        food_agent.update(state_idx, food_action, food_reward, state_idx, done)
        hotel_agent.update(state_idx, hotel_action, hotel_reward, state_idx, done)
        activity_agent.update(state_idx, activity_action, activity_reward, state_idx, done)
        
        # Record rewards
        rewards_history["central_rewards"].append(central_reward)
        rewards_history["food_rewards"].append(food_reward)
        rewards_history["hotel_rewards"].append(hotel_reward)
        rewards_history["activity_rewards"].append(activity_reward)
        rewards_history["global_rewards"].append(global_reward)
        
        # Record budget utilization
        budget_utilization_history.append(info.get("budget_utilization", 0))
        
        # Print episode information 
        print(f"Episode {episode+1}/{episodes}")
        print(f"City: {user_preferences['city']} | Budget: ${user_preferences['budget']:.2f} | Days: {user_preferences['days']}")
        print(f"Actions: Alloc={allocation_action}, Food={food_action}, Hotel={hotel_action}, Activity={activity_action}")
        print(f"Rewards: Central={central_reward:.2f}, Food={food_reward:.2f}, Hotel={hotel_reward:.2f}, Activity={activity_reward:.2f}, Global={global_reward:.2f}")
        print(f"Epsilon: {current_epsilon:.3f}")
        
        # Check if budget is sufficient
        budget_check = info.get("budget_check_result", {})
        if budget_check and not budget_check.get("is_sufficient", True):
            min_required = budget_check.get("min_required", 0)
            min_per_day = budget_check.get("min_per_day", 0)
            suggested_cities = budget_check.get("suggested_cities", [])
            
            print(f"⚠️ BUDGET WARNING: The budget is insufficient for {user_preferences['city']}")
            print(f"  Minimum required: ${min_required:.2f} (${min_per_day:.2f} per day)")
            
            if suggested_cities:
                print(f"  Suggested cities within budget: {', '.join(suggested_cities[:5])}")
                if len(suggested_cities) > 5:
                    print(f"  ...and {len(suggested_cities) - 5} more")
            
            print("-" * 50)
            
            # Skip to next episode if budget is insufficient
            if llm_chain is not None:
                # Generate a special budget warning recommendation
                generate_budget_warning_recommendation(info, llm_chain)
            
            continue
        
        # Print budget allocation
        budget_allocation = info.get("budget_allocation", {})
        print(f"Budget Allocation: Food=${budget_allocation.get('food_budget', 0):.2f}, "
              f"Accommodation=${budget_allocation.get('accommodation_budget', 0):.2f}, "
              f"Activities=${budget_allocation.get('activity_budget', 0):.2f}")
        
        # Print total cost and detailed budget utilization
        total_cost = info.get("total_cost", 0)
        budget_utilization = info.get("budget_utilization", 0) * 100
        print(f"Total Cost: ${total_cost:.2f} | Budget Utilization: {budget_utilization:.1f}%")
        
        # Add category-specific budget utilization in training report
        budget_allocation = info.get("budget_allocation", {})
        food_recs = info.get("food_recommendations", [])
        hotel_rec = info.get("hotel_recommendation", {})
        activity_recs = info.get("activity_recommendations", [])
        
        food_cost = sum(item.get("cost", 0) for item in food_recs)
        hotel_cost = hotel_rec.get("total_cost", 0) if hotel_rec else 0
        activity_cost = sum(item.get("cost", 0) for item in activity_recs)
        
        food_budget = budget_allocation.get("food_budget", 0)
        hotel_budget = budget_allocation.get("accommodation_budget", 0)
        activity_budget = budget_allocation.get("activity_budget", 0)
        
        food_utilization = food_cost/food_budget*100 if food_budget > 0 else 0
        hotel_utilization = hotel_cost/hotel_budget*100 if hotel_budget > 0 else 0
        activity_utilization = activity_cost/activity_budget*100 if activity_budget > 0 else 0
        
        # Record budget utilization data
        info["food_utilization"] = food_utilization/100
        info["hotel_utilization"] = hotel_utilization/100
        info["activity_utilization"] = activity_utilization/100
        
        # Print if this is a redistribution episode
        if info.get("budget_redistribution_performed", False):
            print(f"*** Budget Redistribution Performed: Added extra recommendations to increase utilization ***")
        
        # Print hotel recommendation
        hotel = info.get("hotel_recommendation", {})
        if hotel:
            print(f"Hotel: {hotel.get('name')} - ${hotel.get('cost_per_day'):.2f}/night (Rating: {hotel.get('rating')}/5)")
        else:
            print("No suitable hotel found.")
        
        # Generate LLM recommendation if available
        if llm_chain is not None:
            # Include city, budget, and days in the info dictionary
            info['city'] = user_preferences['city']
            info['budget'] = user_preferences['budget']
            info['days'] = user_preferences['days']
            generate_llm_recommendation(info, llm_chain)
        
        # Progress logging for averages every 10 episodes
        if (episode + 1) % 10 == 0:
            avg_global_reward = np.mean(rewards_history["global_rewards"][-10:])
            avg_central_reward = np.mean(rewards_history["central_rewards"][-10:])
            avg_food_reward = np.mean(rewards_history["food_rewards"][-10:])
            avg_hotel_reward = np.mean(rewards_history["hotel_rewards"][-10:])
            avg_activity_reward = np.mean(rewards_history["activity_rewards"][-10:])
            avg_budget_utilization = np.mean(budget_utilization_history[-10:]) * 100
            
            print(f"Last 10 episodes average rewards:")
            print(f"  Global: {avg_global_reward:.2f}")
            print(f"  Central: {avg_central_reward:.2f}")
            print(f"  Food: {avg_food_reward:.2f}")
            print(f"  Hotel: {avg_hotel_reward:.2f}")
            print(f"  Activity: {avg_activity_reward:.2f}")
            print(f"  Budget Utilization: {avg_budget_utilization:.1f}%")
            print("=" * 50)
        else:
            # Print a separator after each episode
            print("-" * 50)
    
    # Print final summary
    print("\nTraining completed!")
    print(f"Total episodes: {episodes}")
    
    # Calculate final averages
    window_size = min(100, episodes)
    avg_global = np.mean(rewards_history["global_rewards"][-window_size:])
    avg_central = np.mean(rewards_history["central_rewards"][-window_size:])
    avg_food = np.mean(rewards_history["food_rewards"][-window_size:])
    avg_hotel = np.mean(rewards_history["hotel_rewards"][-window_size:])
    avg_activity = np.mean(rewards_history["activity_rewards"][-window_size:])
    avg_budget_utilization = np.mean(budget_utilization_history[-window_size:]) * 100
    
    print(f"Final average rewards (last {window_size} episodes):")
    print(f"  Global: {avg_global:.2f}")
    print(f"  Central: {avg_central:.2f}")
    print(f"  Food: {avg_food:.2f}")
    print(f"  Hotel: {avg_hotel:.2f}")
    print(f"  Activity: {avg_activity:.2f}")
    print(f"  Budget Utilization: {avg_budget_utilization:.1f}%")
    
    # Save trained models
    print(f"\nSaving trained models to {model_dir}/")
    with open(f"{model_dir}/central_agent.pkl", "wb") as f:
        pickle.dump(central_agent.q_table, f)
    
    with open(f"{model_dir}/food_agent.pkl", "wb") as f:
        pickle.dump(food_agent.q_table, f)
    
    with open(f"{model_dir}/hotel_agent.pkl", "wb") as f:
        pickle.dump(hotel_agent.q_table, f)
    
    with open(f"{model_dir}/activity_agent.pkl", "wb") as f:
        pickle.dump(activity_agent.q_table, f)
    
    # Also save the best allocations memory from central agent
    if hasattr(central_agent, 'best_allocations'):
        with open(f"{model_dir}/best_allocations.pkl", "wb") as f:
            pickle.dump(central_agent.best_allocations, f)
    
    print("Models saved successfully!")
    
    # Plot training progress for each agent
    print("\nGenerating training progress plots...")
    
    # Plot global rewards
    plt.figure(figsize=(10, 6))
    plt.plot(rewards_history["global_rewards"])
    plt.xlabel("Episode")
    plt.ylabel("Global Reward")
    plt.title("Global Training Progress")
    plt.savefig(f"{model_dir}/global_training_progress.png")
    plt.close()
    
    # Plot agent-specific rewards
    plt.figure(figsize=(12, 8))
    plt.plot(rewards_history["central_rewards"], label="Central Agent")
    plt.plot(rewards_history["food_rewards"], label="Food Agent")
    plt.plot(rewards_history["hotel_rewards"], label="Hotel Agent")
    plt.plot(rewards_history["activity_rewards"], label="Activity Agent")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.title("Agent-Specific Training Progress")
    plt.legend()
    plt.savefig(f"{model_dir}/agent_specific_training_progress.png")
    plt.close()
    
    # Plot moving averages
    plt.figure(figsize=(12, 8))
    window_size = min(50, episodes)
    
    # Calculate moving averages for each agent
    central_avg = [np.mean(rewards_history["central_rewards"][max(0, i-window_size):i+1]) for i in range(len(rewards_history["central_rewards"]))]
    food_avg = [np.mean(rewards_history["food_rewards"][max(0, i-window_size):i+1]) for i in range(len(rewards_history["food_rewards"]))]
    hotel_avg = [np.mean(rewards_history["hotel_rewards"][max(0, i-window_size):i+1]) for i in range(len(rewards_history["hotel_rewards"]))]
    activity_avg = [np.mean(rewards_history["activity_rewards"][max(0, i-window_size):i+1]) for i in range(len(rewards_history["activity_rewards"]))]
    global_avg = [np.mean(rewards_history["global_rewards"][max(0, i-window_size):i+1]) for i in range(len(rewards_history["global_rewards"]))]
    
    plt.plot(central_avg, label="Central Agent")
    plt.plot(food_avg, label="Food Agent")
    plt.plot(hotel_avg, label="Hotel Agent")
    plt.plot(activity_avg, label="Activity Agent")
    plt.plot(global_avg, label="Global", linestyle="--", linewidth=2)
    
    plt.xlabel("Episode")
    plt.ylabel(f"Average Reward (Window Size: {window_size})")
    plt.title("Training Progress (Moving Average)")
    plt.legend()
    plt.savefig(f"{model_dir}/agent_moving_averages.png")
    plt.close()
    
    # Plot budget utilization
    plt.figure(figsize=(10, 6))
    plt.plot([u * 100 for u in budget_utilization_history])
    plt.axhline(y=90, color='g', linestyle='--', label="90% Target")
    plt.axhline(y=100, color='r', linestyle='--', label="100% Limit")
    plt.xlabel("Episode")
    plt.ylabel("Budget Utilization (%)")
    plt.title("Budget Utilization During Training")
    plt.legend()
    plt.ylim(0, 110)
    plt.savefig(f"{model_dir}/budget_utilization.png")
    plt.close()
    
    # Plot budget utilization moving average
    plt.figure(figsize=(10, 6))
    budget_util_avg = [np.mean(budget_utilization_history[max(0, i-window_size):i+1]) * 100 for i in range(len(budget_utilization_history))]
    plt.plot(budget_util_avg)
    plt.axhline(y=90, color='g', linestyle='--', label="90% Target")
    plt.axhline(y=100, color='r', linestyle='--', label="100% Limit")
    plt.xlabel("Episode")
    plt.ylabel(f"Budget Utilization (%) - {window_size}-Episode Average")
    plt.title("Average Budget Utilization")
    plt.legend()
    plt.ylim(0, 110)
    plt.savefig(f"{model_dir}/budget_utilization_avg.png")
    plt.close()
    
    print(f"Plots saved to {model_dir}/")
    
    return rewards_history


def generate_budget_warning_recommendation(info: Dict[str, Any], llm_chain):
    """
    Generate a warning message when budget is insufficient.
    
    Args:
        info: Information dictionary from the environment step
        llm_chain: LangChain LLM chain
    """
    try:
        # Extract budget check information
        budget_check = info.get("budget_check_result", {})
        min_required = budget_check.get("min_required", 0)
        min_per_day = budget_check.get("min_per_day", 0)
        suggested_cities = budget_check.get("suggested_cities", [])
        
        city = info.get("city", "Unknown")
        budget = info.get("budget", 0)
        days = info.get("days", 0)
        
        # Format the list of suggested cities
        suggested_cities_text = "No alternative cities found within your budget."
        if suggested_cities:
            if len(suggested_cities) > 5:
                suggested_cities_text = f"Consider these alternatives: {', '.join(suggested_cities[:5])} and {len(suggested_cities) - 5} more cities."
            else:
                suggested_cities_text = f"Consider these alternatives: {', '.join(suggested_cities)}."
        
        # Format inputs for the LLM
        llm_input = {
            "city": city,
            "budget": budget,
            "days": days,
            "min_required": min_required,
            "min_per_day": min_per_day,
            "suggested_cities": suggested_cities_text
        }
        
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
        print("\n=== LLM Budget Warning ===")
        print(result.get("text", "Budget is insufficient for this trip. Please consider increasing your budget or choosing a different destination."))
        print("===========================\n")
        
    except Exception as e:
        print(f"Error generating budget warning: {e}")


def generate_llm_recommendation(info: Dict[str, Any], llm_chain):
    """
    Generate a natural language recommendation using the LLM chain.
    
    Args:
        info: Information dictionary from the environment step
        llm_chain: LangChain LLM chain
    """
    try:
        # Prepare input for the LLM
        hotel = info.get("hotel_recommendation", {})
        food_items = info.get("food_recommendations", [])
        activities = info.get("activity_recommendations", [])
        
        # Format inputs for the LLM
        llm_input = {
            "city": info.get("city", "Unknown"),
            "budget": info.get("budget", 0),
            "days": info.get("days", 0),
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
        
        # Print the recommendation
        print("\n=== LLM Generated Recommendation ===")
        print(result.get("text", "Failed to generate recommendation"))
        print("=====================================\n")
        
    except Exception as e:
        print(f"Error generating LLM recommendation: {e}")