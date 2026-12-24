# src/exception.py
import sys
from src.logger import logger


def error_message_detail(error: Exception, error_detail: sys) -> str:
    """Extracts the exact script name, line number, and error message from a traceback."""
    _, _, exc_tb = error_detail.exc_info()
    if exc_tb is not None:
        file_name = exc_tb.tb_frame.f_code.co_filename
        line_number = exc_tb.tb_lineno
    else:
        file_name = "Unknown"
        line_number = 0

    return (
        f"Error occurred in python script [{file_name}] "
        f"at line number [{line_number}]: {str(error)}"
    )


class CustomException(Exception):
    """Custom exception wrapper that logs detailed file and line traceback info."""

    def __init__(self, error_message: Exception, error_detail: sys):
        super().__init__(str(error_message))
        self.error_message = error_message_detail(error_message, error_detail=error_detail)
        logger.error(self.error_message)

    def __str__(self) -> str:
        return self.error_message