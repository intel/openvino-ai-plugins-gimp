#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Run optimum-cli with the Python 3.14 export compatibility fix applied."""

import functools
import sys


def apply_python314_fix():
    if sys.version_info < (3, 14):
        return

    from optimum.utils.normalized_config import NormalizedConfig

    if isinstance(NormalizedConfig.with_args(), staticmethod):
        return

    def with_args(cls, allow_new=False, **kwargs):
        return staticmethod(functools.partial(cls, allow_new=allow_new, **kwargs))

    NormalizedConfig.with_args = classmethod(with_args)


if __name__ == "__main__":
    apply_python314_fix()
    from optimum.commands.optimum_cli import main

    sys.argv[0] = "optimum-cli"
    sys.exit(main())
