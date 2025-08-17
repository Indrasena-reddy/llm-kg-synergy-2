"""
Logging setup utilities for the Medical KG-LLM Fusion system
"""

import logging
import sys
from pathlib import Path
from typing import Optional

import wandb
from loguru import logger


def setup_logging(
    log_level: str = "INFO",
    log_file: Optional[str] = "logs/system.log",
    enable_wandb: bool = False,
    wandb_config: Optional[dict] = None,
) -> None:
    """
    Setup comprehensive logging for the system
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Path to log file
        enable_wandb: Whether to enable Weights & Biases logging
        wandb_config: W&B configuration dictionary
    """

    # Remove default loguru handler
    logger.remove()

    # Console handler with colors
    logger.add(
        sys.stdout,
        level=log_level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:"
            "<cyan>{function}</cyan>:"
            "<cyan>{line}</cyan> - "
            "<level>{message}</level>"
        ),
        colorize=True,
    )

    # File handler
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        logger.add(
            log_file,
            level=log_level,
            format=(
                "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | "
                "{name}:{function}:{line} - {message}"
            ),
            rotation="10 MB",
            retention="7 days",
            compression="zip",
        )

    # Setup standard logging to work with loguru
    class InterceptHandler(logging.Handler):
        def emit(self, record):
            # Get corresponding Loguru level if it exists
            try:
                level = logger.level(record.levelname).name
            except ValueError:
                level = record.levelno

            # Find caller from where originated the logged message
            frame, depth = sys._getframe(6), 6
            while frame and frame.f_code.co_filename == logging.__file__:
                frame = frame.f_back
                depth += 1

            logger.opt(depth=depth, exception=record.exc_info).log(
                level, record.getMessage()
            )

    # Intercept standard logging
    logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)

    # Setup W&B logging if enabled
    if enable_wandb and wandb_config:
        try:
            wandb.init(
                project=wandb_config.get("project", "medical-kg-llm-fusion"),
                entity=wandb_config.get("entity"),
                config=wandb_config,
            )
            logger.info("Weights & Biases logging initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize W&B: {e}")

    logger.info(f"Logging setup complete - Level: {log_level}")


def get_logger(name: str):
    """Get a logger instance with the given name"""
    return logger.bind(name=name)


class LoggerMixin:
    """Mixin class to add logging capabilities to any class"""

    @property
    def logger(self):
        if not hasattr(self, "_logger"):
            self._logger = get_logger(self.__class__.__name__)
        return self._logger
