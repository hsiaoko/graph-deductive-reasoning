#!/usr/bin/env python3
"""Extend the Scale-0.5 panel with 4-SM and 10-SM MPS allocations."""

import run_scale05 as panel

base = panel.base
base.QUOTAS = (5, 13)


if __name__ == "__main__":
    base.main()
