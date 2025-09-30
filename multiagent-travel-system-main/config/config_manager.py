"""
Configuration management system for the Travel Recommendation System.
Handles loading, validation, and access to configuration settings.
"""

import os
import yaml
from typing import Dict, Any, List, Optional
from pathlib import Path
import logging
from dataclasses import dataclass, field

@dataclass
class EnvironmentConfig:
    """Configuration for environment settings."""
    data_paths: Dict[str, str] = field(default_factory=dict)
    discretization: Dict[str, List] = field(default_factory=dict)

@dataclass
class AgentConfig:
    """Configuration for agent settings."""
    n_actions: int = 3
    alpha: float = 0.1
    gamma: float = 0.9
    epsilon: float = 0.2
    allocation_strategies: Optional[List[List[float]]] = None

@dataclass
class TrainingConfig:
    """Configuration for training settings."""
    episodes: int = 100
    budget_range: List[float] = field(default_factory=lambda: [500, 3000])
    days_range: List[int] = field(default_factory=lambda: [2, 10])
    epsilon_decay: Dict[str, float] = field(default_factory=dict)
    model_save_directory: str = "trained_models"
    plot_generation: bool = True
    progress_report_interval: int = 10

@dataclass
class LLMConfig:
    """Configuration for LLM settings."""
    model_name: str = "gpt-3.5-turbo"
    temperature: float = 0.5
    max_tokens: int = 500
    timeout: int = 30
    retry_attempts: int = 3
    prompts: Dict[str, str] = field(default_factory=dict)

class ConfigManager:
    """
    Manages configuration loading, validation, and access.
    Supports environment variable overrides and configuration validation.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the configuration manager.
        
        Args:
            config_path: Path to the configuration file. If None, uses default path.
        """
        self.config_path = config_path or self._get_default_config_path()
        self._config: Dict[str, Any] = {}
        self._environment_config: Optional[EnvironmentConfig] = None
        self._training_config: Optional[TrainingConfig] = None
        self._llm_config: Optional[LLMConfig] = None
        
        # Load configuration on initialization
        self.load_config()
    
    def _get_default_config_path(self) -> str:
        """Get the default configuration file path."""
        current_dir = Path(__file__).parent
        return str(current_dir / "config.yaml")
    
    def load_config(self) -> None:
        """Load configuration from YAML file with environment variable overrides."""
        try:
            if not os.path.exists(self.config_path):
                raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
            
            with open(self.config_path, 'r') as file:
                self._config = yaml.safe_load(file)
            
            # Apply environment variable overrides
            self._apply_environment_overrides()
            
            # Initialize typed configuration objects
            self._initialize_typed_configs()
            
            print(f"Configuration loaded successfully from {self.config_path}")
            
        except Exception as e:
            print(f"Failed to load configuration: {e}")
            raise
    
    def _apply_environment_overrides(self) -> None:
        """Apply environment variable overrides to configuration."""
        env_mappings = {
            'TRAVEL_REC_EPISODES': ('training', 'episodes', int),
            'TRAVEL_REC_LLM_MODEL': ('llm', 'model_name', str),
            'TRAVEL_REC_LLM_TEMPERATURE': ('llm', 'temperature', float),
            'TRAVEL_REC_ALPHA': ('agents', 'central_agent', 'alpha', float),
            'TRAVEL_REC_GAMMA': ('agents', 'central_agent', 'gamma', float),
            'TRAVEL_REC_EPSILON': ('agents', 'central_agent', 'epsilon', float),
        }
        
        for env_var, config_path in env_mappings.items():
            if env_var in os.environ:
                value = os.environ[env_var]
                try:
                    # Convert to appropriate type
                    if len(config_path) == 3:
                        section, key, var_type = config_path
                        value = var_type(value)
                        if section not in self._config:
                            self._config[section] = {}
                        self._config[section][key] = value
                    elif len(config_path) == 4:
                        section, subsection, key, var_type = config_path
                        value = var_type(value)
                        if section not in self._config:
                            self._config[section] = {}
                        if subsection not in self._config[section]:
                            self._config[section][subsection] = {}
                        self._config[section][subsection][key] = value
                    
                    print(f"Applied environment override: {env_var} = {value}")
                    
                except ValueError as e:
                    print(f"Invalid value for {env_var}: {value}. {e}")
    
    def _initialize_typed_configs(self) -> None:
        """Initialize typed configuration objects from loaded config."""
        try:
            # Environment configuration
            env_config = self._config.get('environment', {})
            self._environment_config = EnvironmentConfig(
                data_paths=env_config.get('data_paths', {}),
                discretization=env_config.get('discretization', {})
            )
            
            # Training configuration
            training_config = self._config.get('training', {})
            self._training_config = TrainingConfig(
                episodes=training_config.get('episodes', 100),
                budget_range=training_config.get('budget_range', [500, 3000]),
                days_range=training_config.get('days_range', [2, 10]),
                epsilon_decay=training_config.get('epsilon_decay', {}),
                model_save_directory=training_config.get('model_save_directory', 'trained_models'),
                plot_generation=training_config.get('plot_generation', True),
                progress_report_interval=training_config.get('progress_report_interval', 10)
            )
            
            # LLM configuration
            llm_config = self._config.get('llm', {})
            self._llm_config = LLMConfig(
                model_name=llm_config.get('model_name', 'gpt-3.5-turbo'),
                temperature=llm_config.get('temperature', 0.5),
                max_tokens=llm_config.get('max_tokens', 500),
                timeout=llm_config.get('timeout', 30),
                retry_attempts=llm_config.get('retry_attempts', 3),
                prompts=llm_config.get('prompts', {})
            )
            
        except Exception as e:
            print(f"Failed to initialize typed configurations: {e}")
            raise
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get a configuration value using dot notation.
        
        Args:
            key: Configuration key in dot notation (e.g., 'agents.central_agent.alpha')
            default: Default value if key is not found
            
        Returns:
            Configuration value or default
        """
        keys = key.split('.')
        value = self._config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any) -> None:
        """
        Set a configuration value using dot notation.
        
        Args:
            key: Configuration key in dot notation
            value: Value to set
        """
        keys = key.split('.')
        config = self._config
        
        # Navigate to the parent dictionary
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        # Set the value
        config[keys[-1]] = value
    
    def validate_config(self) -> List[str]:
        """
        Validate the loaded configuration.
        
        Returns:
            List of validation errors, empty if configuration is valid
        """
        errors = []
        
        # Validate required sections
        required_sections = ['environment', 'agents', 'training', 'llm']
        for section in required_sections:
            if section not in self._config:
                errors.append(f"Missing required configuration section: {section}")
        
        # Validate agent configuration
        if 'agents' in self._config:
            central_config = self._config['agents'].get('central_agent', {})
            if 'n_actions' not in central_config:
                errors.append("Missing central_agent.n_actions configuration")
            
            allocation_strategies = central_config.get('allocation_strategies', [])
            if not allocation_strategies:
                errors.append("Missing central_agent.allocation_strategies configuration")
            else:
                for i, strategy in enumerate(allocation_strategies):
                    if len(strategy) != 3:
                        errors.append(f"Allocation strategy {i} must have exactly 3 values")
                    if abs(sum(strategy) - 1.0) > 0.01:
                        errors.append(f"Allocation strategy {i} values must sum to 1.0")
        
        return errors
    
    @property
    def environment(self) -> EnvironmentConfig:
        """Get environment configuration."""
        return self._environment_config
    
    @property
    def training(self) -> TrainingConfig:
        """Get training configuration."""
        return self._training_config
    
    @property
    def llm(self) -> LLMConfig:
        """Get LLM configuration."""
        return self._llm_config
    
    def get_agent_config(self, agent_type: str) -> AgentConfig:
        """
        Get configuration for a specific agent type.
        
        Args:
            agent_type: Type of agent ('central_agent' or 'specialized_agents')
            
        Returns:
            AgentConfig object
        """
        agents_config = self._config.get('agents', {})
        agent_config = agents_config.get(agent_type, {})
        
        return AgentConfig(
            n_actions=agent_config.get('n_actions', 3),
            alpha=agent_config.get('alpha', 0.1),
            gamma=agent_config.get('gamma', 0.9),
            epsilon=agent_config.get('epsilon', 0.2),
            allocation_strategies=agent_config.get('allocation_strategies')
        )


# Global configuration instance
_config_manager: Optional[ConfigManager] = None

def get_config() -> ConfigManager:
    """Get the global configuration manager instance."""
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager()
    return _config_manager

def initialize_config(config_path: Optional[str] = None) -> ConfigManager:
    """Initialize the global configuration manager with a specific config file."""
    global _config_manager
    _config_manager = ConfigManager(config_path)
    return _config_manager