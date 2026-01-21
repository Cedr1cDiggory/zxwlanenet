import importlib


class CfgDict:

    def __init__(self, d):
        self.__dict__ = d


def set_cfg_from_file(cfg_path):
    spec = importlib.util.spec_from_file_location('cfg_file', cfg_path)
    cfg_file = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg_file)
    return CfgDict(cfg_file.cfg)
