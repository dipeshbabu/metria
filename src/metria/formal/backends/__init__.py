"""Explicitly registered formal backends; nothing is discovered or loaded dynamically."""

from . import smtlib

BACKENDS = {"smtlib": smtlib}

__all__ = ["BACKENDS", "smtlib"]
