import importlib
import os
from typing import get_args, get_origin, Literal

import streamlit as st
from pydantic import ValidationError
from pydantic_settings import BaseSettings

from context_retriever.rag.config import RAGConfig

from utils import app_state


def main():
    st.set_page_config(page_title="Context Retriever - Config manager")

    st.title("Context Retriever configuration manager")

    config = app_state._get_config_from_app_state()
    original_config = app_state._get_config_from_app_state(is_original=True)

    st.sidebar.header("Config status")
    if config == original_config:
        st.sidebar.info("Using default configuration")
    else:
        st.sidebar.warning("Using user-modified configuration")

    explore_tab, update_tab = st.tabs(["Explore config", "Update config"])
    with explore_tab:
        _display_nested_config(config)

    with update_tab:
        with st.container(horizontal=True, horizontal_alignment="right"):
            reset = st.button("Reset config")
            if reset:
                config = app_state._get_config_from_app_state(is_original=True)
                app_state._add_config_to_app_state(config)
                st.rerun()

        _display_update_config_form(config)


def _display_nested_config(config: "RAGConfig"):
    exclude = []

    for name, field in type(config).model_fields.items():
        origin = get_origin(field.annotation) or field.annotation
        if isinstance(origin, type) and issubclass(origin, BaseSettings):
            exclude.append(name)

    config_dict = config.model_dump(exclude=set(exclude), exclude_computed_fields=True)
    if config_dict:
        st.markdown(config.__doc__)
        st.json(config_dict)

        try:
            _ = getattr(config, "provider_api_key", None) or getattr(config, "embedding_provider_api_key", None)
        except ValueError:
            st.warning("Provider API key not set.")

    if exclude:
        # Recurse into nested BaseSettings
        for name in exclude:
            nested_config = getattr(config, name)

            formatted_name = name.replace("_", " ").capitalize()
            with st.expander(formatted_name, expanded=False):
                _display_nested_config(nested_config)


def _display_update_config_form(config: "RAGConfig"):
    with st.form("config_update"):
        values, api_keys = _display_update_config(config)

        submitted = st.form_submit_button("Update")

    if submitted:
        try:
            actual_config_values, actual_api_keys = _validate_new_config(values, api_keys)
        except Exception:
            return

        try:
            new_config = RAGConfig(**actual_config_values)
        except Exception:
            st.error("Unable to update the app config: faced unexpected error")
        else:
            st.success("App config updated successfully")
            app_state._add_config_to_app_state(new_config)

            for api_key_env_var, api_key in actual_api_keys.items():
                os.environ[api_key_env_var] = api_key

            st.rerun()


def _display_update_config(config: "RAGConfig"):
    model_instance = type(config)

    values, api_keys = {}, {}
    for name, field in model_instance.model_fields.items():
        raw_annotation = field.annotation
        annotation = get_origin(raw_annotation) or raw_annotation

        default_value = getattr(config, name)

        formatted_name = name.replace("_", " ").capitalize()
        kwargs = {"label": formatted_name, "help": field.description}

        if isinstance(annotation, type) and issubclass(annotation, BaseSettings):
            nested_config = getattr(config, name)
            with st.expander(label=formatted_name):
                value, nested_api_keys = _display_update_config(nested_config)
                api_keys |= nested_api_keys
        elif annotation is bool:
            value = st.toggle(**kwargs, value=default_value)
        elif annotation is int:
            value = st.number_input(**kwargs, min_value=0, value=default_value)
        elif annotation is Literal:
            options = get_args(raw_annotation)
            value = st.selectbox(**kwargs, options=options, index=options.index(default_value))

            if "model_provider" in name:
                provider = getattr(config, name)
                api_key_env_var, api_key = _add_api_key_expander(provider, model_instance=model_instance)
                api_keys[api_key_env_var] = api_key
        else:
            value = st.text_input(**kwargs, value=None, placeholder=default_value)

        if value is not None and value != default_value:
            values[name] = value

    return values, api_keys


def _add_api_key_expander(provider: str, model_instance: "BaseSettings") -> tuple[str, str]:
    with st.expander(
        "Set provider API key",
        expanded=False,
        key=f"{model_instance.__name__}-{provider}-api-key-expander",
    ):
        api_key = st.text_input(
            "API key",
            help="API key value, which will be stored in the environment variable defined down below",
            key=f"{model_instance.__name__}-{provider}-api-key-value",
        )
        api_key_env_var = st.text_input(
            "API key env var",
            value=f"{provider}_api_key".upper(),
            help="Should match the expected environment variable name for the given provider",
            key=f"{model_instance.__name__}-{provider}-api-key-env-var",
        )

    return api_key_env_var, api_key


def _validate_new_config(values: dict, api_keys, *, is_root: bool = True) -> dict:
    actual_values = {}
    invalid_nested_configs = []

    for key, val in values.items():
        # empty values
        if not val:
            continue

        # leaf values
        if not isinstance(val, dict):
            actual_values[key] = val
            continue

        # recurse first to detect nested errors ASAP
        nested_values, _ = _validate_new_config(val, api_keys, is_root=False)

        config_class = _get_config_class_or_none(key)
        if config_class is None:
            continue
        
        try:
            config_class(**nested_values)
        except ValidationError:
            config_name = key.replace("_", " ").capitalize()
            st.toast(
                f"Invalid values for {config_name} config",
                icon=":material/warning:",
                duration="infinite",
            )
            invalid_nested_configs.append(key)
        else:
        # if nested_values:
            actual_values[key] = nested_values

    if is_root:
        if actual_values:
            with st.expander("Config changes", expanded=False):
                st.json(actual_values)

        if invalid_nested_configs:
            st.error("Unable to update the app config: validation failed")
            raise ValueError()

        api_keys = {api_key_env_var: api_key for api_key_env_var, api_key in api_keys.items() if api_key}
        if api_keys:
            with st.expander("API key changes", expanded=False):
                st.json(list(api_keys))

    return actual_values, api_keys


def _get_config_class_or_none(key: str) -> "BaseSettings | None":
    config_class_name_prefix = key.replace("_", " ").title().replace(" ", "")
    try:
        module = importlib.import_module(f"context_retriever.rag.{key}.config")
    except ModuleNotFoundError:
        return None
    
    config_class = getattr(module, f"{config_class_name_prefix}Config", None)
    return config_class


main()
