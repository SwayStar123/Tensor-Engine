"""Shared exact-configuration gate for preregistered experiments."""


def analysis_label(configuration, registered_configuration):
    return "registered" if configuration == registered_configuration else "exploratory"
