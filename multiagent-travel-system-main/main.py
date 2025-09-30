import os
import pandas as pd
import numpy as np
from dotenv import load_dotenv

# Import agents
from agents.central_agent import CentralAgent
from agents.specialized_agents import FoodAgent, AccommodationAgent, ActivityAgent

# Import environment
from  travel_env import TravelEnv

# Import training utilities
from train import train_agents

# Import LangChain components
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

def main():
    # Load environment variables (including OPENAI_API_KEY)
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY is not set in your environment variables.")

    # 1. Load datasets for each agent
    food_data = pd.read_csv("data/restaurants.csv")
    hotel_data = pd.read_csv("data/hotels.csv")
    activity_data = pd.read_csv("data/activities.csv")
    
    print(f"Loaded food data with {len(food_data)} restaurants")
    print(f"Loaded hotel data with {len(hotel_data)} hotels")
    print(f"Loaded activity data with {len(activity_data)} activities")

    # 2. Define bin edges for discretization
    budget_bin_edges = [0, 500, 1000, 2000, 3000, 5000, 10000]
    days_bin_edges = [0, 2, 4, 7, 10, 14, 30]
    
    # 3. Initialize the travel environment
    env = TravelEnv(
        food_data=food_data,
        hotel_data=hotel_data,
        activity_data=activity_data,
        budget_bin_edges=budget_bin_edges,
        days_bin_edges=days_bin_edges
    )
    
    # 4. Compute total number of discrete states and actions
    n_states = env.num_states  # Number of state combinations
    n_allocation_actions = 5   # Different budget allocation strategies
    n_food_actions = 3         # Different food recommendation strategies
    n_hotel_actions = 3        # Different hotel recommendation strategies
    n_activity_actions = 3     # Different activity recommendation strategies
    
    # 5. Create agents
    central_agent = CentralAgent(
        n_states=n_states,
        n_actions=n_allocation_actions,
        alpha=0.1,
        gamma=0.9,
        epsilon=0.2
    )
    
    food_agent = FoodAgent(
        n_states=n_states,
        n_actions=n_food_actions,
        restaurant_data=food_data,
        alpha=0.1,
        gamma=0.9,
        epsilon=0.2
    )
    
    hotel_agent = AccommodationAgent(
        n_states=n_states,
        n_actions=n_hotel_actions,
        hotel_data=hotel_data,
        alpha=0.1,
        gamma=0.9,
        epsilon=0.2
    )
    
    activity_agent = ActivityAgent(
        n_states=n_states,
        n_actions=n_activity_actions,
        activity_data=activity_data,
        alpha=0.1,
        gamma=0.9,
        epsilon=0.2
    )
    
    # 6. Set up LangChain LLM components for generating natural language recommendations
    prompt_template = PromptTemplate(
        input_variables=[
            "city", "budget", "days", "total_cost",
            "hotel_name", "hotel_cost", "hotel_rating",
            "food_options", "activity_options"
        ],
        template=(
            "You are a travel agent. Provide a concise 2-3 paragraph itinerary based on the following data.\n\n"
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
            "Give a small weather summary of the location if we have time.\n"
            "Your itinerary:"
        )
    )
    
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.5)
    chain = LLMChain(llm=llm, prompt=prompt_template)
    
    # 7. Train agents
    print("Starting agent training...")
    rewards = train_agents(
        env=env,
        central_agent=central_agent,
        food_agent=food_agent,
        hotel_agent=hotel_agent,
        activity_agent=activity_agent,
        llm_chain=chain,
        episodes=100,  # Reduced for faster execution
        cities=None,   # Will use all cities in the datasets
        budget_range=(500, 3000),
        days_range=(2, 10),
        model_dir="trained_models"
    )
    
    print("Training complete! Models saved to 'trained_models' directory.")
    
   

if __name__ == "__main__":
    main()