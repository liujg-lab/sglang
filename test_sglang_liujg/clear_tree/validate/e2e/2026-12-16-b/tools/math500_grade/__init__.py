"""MATH-500 answer grading copied from openai/prm800k prm800k/grading.

grade_answer(model_answer, ground_truth) is the checker used for that split.
"""

from .grader import grade_answer

__all__ = ["grade_answer"]
