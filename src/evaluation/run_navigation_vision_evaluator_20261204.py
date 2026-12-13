"""Unmodified author navigation with an explicit cache epoch at environment reset.

The original evaluator, navigation policy, request payload, action parser and
timers execute unchanged. The only extra operation is a tiny atomic CPU epoch
file written before reset, so warmups and each episode have isolated caches.
"""
import json
import os
from pathlib import Path
import sys

import run_navigation_precision_diagnostic as original


def main():
    args = sys.argv[1:]
    position = args.index('--cache-service-dir')
    service = Path(args[position+1]).resolve()
    del args[position:position+2]
    sys.argv = [sys.argv[0]]+args
    assert service.is_dir()
    make_env = original.make_env
    counter = [0]

    class EpochEnv:
        def __init__(self, env):
            self._env = env

        def __getattr__(self, name):
            return getattr(self._env, name)

        def reset(self, *args, **kwargs):
            counter[0] += 1
            value = dict(epoch=f'{os.getpid()}:{counter[0]}', reason='environment_reset_before_rgb_request')
            path = service/'vision_cache_epoch.json'
            temporary = path.with_name(path.name+'.tmp')
            temporary.write_text(json.dumps(value)+'\n',encoding='utf-8')
            temporary.replace(path)
            return self._env.reset(*args, **kwargs)

    def wrapped_make_env(*args, **kwargs):
        env, config = make_env(*args, **kwargs)
        return EpochEnv(env), config

    original.make_env = wrapped_make_env
    original.main()


if __name__ == '__main__':
    main()
