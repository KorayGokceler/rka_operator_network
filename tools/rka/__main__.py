"""Runs the command without installing anything:  python tools/rka doctor"""
import sys

from rka_cli.cli import main

sys.exit(main())
