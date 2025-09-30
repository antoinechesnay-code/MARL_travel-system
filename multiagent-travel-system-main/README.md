# Multi-Agent Reinforcement Learning Travel Recommendation System

**Academic Project - Loughborough University London**  
**Course:** LLP131 Reinforcement Learning  
**Student:** Mohamed Eid (F417057)  
**Institute of Digital Technology**

![Python](https://img.shields.io/badge/python-v3.8+-blue.svg) ![Q-Learning](https://img.shields.io/badge/RL-Q--Learning-green.svg) ![MARL](https://img.shields.io/badge/Multi--Agent-RL-orange.svg) ![Status](https://img.shields.io/badge/status-active-success.svg)

## 🎯 Project Overview

This project addresses the complex challenge of **budget-optimized travel planning** through a novel Multi-Agent Reinforcement Learning (MARL) framework. Unlike traditional travel planning tools that provide overwhelming options without personalization, our system uses collaborative AI agents to optimize recommendations across multiple travel domains while respecting budget constraints.

### Core Problem Statement

Travel planning involves numerous decisions about accommodation, food, and activities while constrained by budget limitations. Current solutions fall short by:
- Providing overwhelming options without budget optimization
- Lacking coordination between different travel components
- Failing to maximize budget utilization efficiently
- Missing personalized recommendations based on user constraints

### Our Solution

A hierarchical MARL system where:
- **Central Agent**: Manages overall budget allocation using 12 different strategies
- **Food Agent**: Optimizes restaurant recommendations (quality, variety, cost)
- **Hotel Agent**: Finds suitable accommodation within budget constraints
- **Activity Agent**: Suggests activities maximizing user experience

## 🏗️ Technical Architecture

### Multi-Agent System Design

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Central Agent │    │   Food Agent    │    │   Hotel Agent   │
│ Budget Allocation│    │ Restaurant Recs │    │ Accommodation   │
│ 12 Strategies    │    │ 3 Strategies    │    │ 3 Strategies    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         └───────────────────────┼───────────────────────┘
                                 │
                    ┌─────────────────┐
                    │ Activity Agent  │
                    │ Activity Recs   │
                    │ 3 Strategies    │
                    └─────────────────┘
```

### Key Technical Features

- **Q-Learning Algorithm**: Each agent learns optimal policies through temporal difference learning
- **State Space**: 36 discrete states (6 budget bins × 6 duration bins)
- **Reward Functions**: Agent-specific rewards promoting quality, variety, and budget optimization
- **Dynamic Reallocation**: Automatic budget redistribution when initial allocations fail
- **Budget Validation**: Real-world minimum cost data for UK cities

## 🔬 Academic Research Contributions

### Novel Approach
- **Hierarchical MARL**: First application of coordinated multi-agent learning to travel planning
- **Budget-Centric Design**: Systematic optimization of budget utilization across travel domains
- **Agent Specialization**: Domain-specific reward functions encouraging specialized learning

### Technical Innovation
- **Multi-phase Selection**: Quality-first then budget-maximization approach
- **Collaborative Rewards**: Global reward system ensuring agent coordination
- **Adaptive Allocation**: Dynamic budget reallocation based on real-time constraints

## 📊 Experimental Results

### Training Performance (100 Episodes)

| Metric | Last 10 Episodes | Overall Average |
|--------|-----------------|-----------------|
| **Global Reward** | 1.63 | 0.77 |
| **Central Agent** | 2.63 | 1.19 |
| **Food Agent** | 1.79 | 0.95 |
| **Budget Utilization** | **69.7%** | 48.5% |

### Key Findings
- ✅ **30% improvement** in budget utilization through learning
- ✅ **Agent coordination** demonstrated through synchronized reward patterns
- ✅ **Quality maintenance** while optimizing for budget constraints
- ✅ **Stable performance** achieved after 50 training episodes

## 🚀 Quick Start

### Installation
```bash
git clone https://github.com/yourusername/travel-recommendation-rl
cd travel-recommendation-rl
pip install -r requirements.txt
```

### Environment Setup
```bash
# Copy the example environment file
cp .env.example .env

# Edit .env and add your actual OpenAI API key
# OPENAI_API_KEY=your_actual_api_key_here
```

### Training the System
```bash
python main.py
```

### Running Tests
```bash
python run_tests.py
```

### Interactive Testing
```bash
python test.py
```

## 📈 System Performance

### Test Scenarios

| Scenario | Budget | Duration | Utilization | Status |
|----------|--------|----------|-------------|--------|
| Budget Trip | £1,000 | 3 days | 60.6% | ✅ |
| Standard Trip | £2,500 | 5 days | 29.3% | ✅ |
| Weekend Getaway | £800 | 2 days | 61.3% | ✅ |
| Luxury Trip | £5,000 | 7 days | 17.2% | ✅ |

### Example Output
```
Scenario: Budget Trip - London, £1000, 3 days
Budget Allocation: Food £300, Hotel £500, Activities £200
Hotel: Cityscape Lodge of London - £63/night (Rating: 4.0/5)
Restaurants: 5 recommendations
  1. Pirate's Plate of London - £11 (Rating: 3.5/5)
  2. Mermaid's Grotto of London - £20 (Rating: 3.5/5)
  3. Elf Grove Eatery of London - £25 (Rating: 5.0/5)
Activities: 5 recommendations
  1. Secret Escape Voyage in London - £13 (Rating: 4.0/5)
  2. Historic Trail Journey in London - £19 (Rating: 3.0/5)
Total Cost: £606.00 | Budget Utilization: 60.6%
```

## 🛠️ Technical Implementation

### Agent Architecture

#### Central Agent
- **12 Budget Allocation Strategies**: From accommodation-focused to activity-focused
- **Memory System**: Remembers successful allocations for similar scenarios
- **Dynamic Reallocation**: Redistributes unused budget automatically

#### Food Agent
- **3 Selection Strategies**: Budget-focused, Rating-focused, Balanced
- **Multi-phase Algorithm**: Core selection → Budget filling → Final utilization
- **Reward Components**: Quality (30%), Variety (20%), Budget Utilization (50%)

#### Hotel & Activity Agents
- **Constraint Handling**: Accommodation as essential trip component
- **Quality Optimization**: Balance between cost and ratings
- **Variety Promotion**: Encourage diverse recommendations

### Configuration System
```yaml
# config/config.yaml
training:
  episodes: 100
  budget_range: [500, 3000]
  days_range: [2, 10]

agents:
  central_agent:
    alpha: 0.1
    gamma: 0.9
    epsilon: 0.2
```

## 📁 Project Structure

```
travel-recommendation-rl/
├── agents/                 # Multi-agent implementations
│   ├── central_agent.py    # Budget allocation agent
│   └── specialized_agents.py # Food, hotel, activity agents
├── config/                 # Configuration management
│   ├── config.yaml        # System parameters
│   └── config_manager.py  # Configuration handling
├── data/                   # UK cities travel data
│   ├── restaurants.csv    # 125 restaurants across 25 cities
│   ├── hotels.csv         # 125 hotels with ratings
│   ├── activities.csv     # 125 activities
│   └── UK_Min_Cost_Per_Day.csv # Budget validation data
├── tests/                  # Comprehensive test suite
├── trained_models/         # Q-tables and learned strategies
├── main.py                # Training script
├── test.py                # Interactive interface
└── requirements.txt       # Dependencies
```

## 🧪 Research Validation

### Experimental Design
- **Training Episodes**: 100 episodes with epsilon decay
- **Cities Covered**: 25 UK cities with complete datasets
- **Data Sources**: Google Places API + generated data
- **Evaluation Metrics**: Reward convergence, budget utilization, recommendation quality

### Statistical Results
- **Learning Convergence**: Achieved after ~50 episodes
- **Budget Optimization**: 69.7% utilization in final episodes (vs 48.5% overall)
- **Agent Coordination**: Synchronized reward patterns indicate successful collaboration

## 🔮 Future Research Directions

### Immediate Enhancements
- **Personalization**: Dietary restrictions, user preferences integration
- **Time-aware Scheduling**: Real-time itinerary generation
- **Seasonal Adaptation**: Dynamic cost models for seasonal variations

### Long-term Research
- **Deep RL Integration**: Neural network-based value functions
- **Real-time API Integration**: Live pricing and availability
- **Multi-objective Optimization**: Pareto-optimal solutions for competing objectives

## 🎓 Academic Context

This research demonstrates practical applications of multi-agent reinforcement learning in real-world optimization problems. The work contributes to:

- **Multi-Agent Systems**: Novel coordination mechanisms for budget allocation
- **Recommendation Systems**: Budget-constrained collaborative filtering
- **Travel Technology**: AI-driven personalized trip planning

### Limitations Acknowledged
- **Static Cost Model**: Fixed pricing without seasonal variations
- **Dataset Constraints**: Limited by API restrictions and generated data
- **Unused Features**: Cuisine diversity and location proximity not fully utilized


## 🤝 Contributing

This is an academic research project. For questions or collaboration inquiries, please contact through the university channels.

## 📄 License

This project is for academic and research purposes. Please reference appropriately if used in academic work.

## 🙏 Acknowledgments

- **Loughborough University London** for the academic framework
- **Institute of Digital Technology** for research support
- **OpenAI** for LLM integration capabilities
- **Google Places API** for real-world data access

---

**Research Status**: Completed as part of MSc program requirements  
**Paper Reference**: Reinforcement_Learning-LLP131-F417057.pdf
