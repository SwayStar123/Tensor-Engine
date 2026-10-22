"""Shared exact-configuration gate for preregistered experiments."""


def analysis_label(configuration, registered_configuration):
    return "confirmatory" if configuration == registered_configuration else "exploratory"
