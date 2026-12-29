"""Offline tests for account-scoped Gemini web URL helpers."""

import unittest

from gemini_webapi.utils.urls import (
    authuser_app_path,
    with_authuser,
    with_authuser_path,
    with_authuser_query,
)


class TestAuthuserUrlHelpers(unittest.TestCase):
    def test_with_authuser_scopes_path_and_preserves_query_and_fragment(self):
        assert (
            with_authuser("https://gemini.google.com/app?hl=en#frag", 2)
            == "https://gemini.google.com/u/2/app?hl=en#frag"
        )
        assert (
            with_authuser("https://gemini.google.com/u/2/app", 2)
            == "https://gemini.google.com/u/2/app"
        )
        assert (
            with_authuser("https://gemini.google.com/u/1/app", 2)
            == "https://gemini.google.com/u/2/app"
        )
        assert with_authuser("https://gemini.google.com/app", 0) == "https://gemini.google.com/app"
        assert (
            with_authuser("https://gemini.google.com/u/1/app?hl=en#frag", 0)
            == "https://gemini.google.com/app?hl=en#frag"
        )
        assert (
            with_authuser("https://gemini.google.com/u/0/app", 0) == "https://gemini.google.com/app"
        )

    def test_with_authuser_path_scopes_and_replaces_existing_prefix(self):
        assert with_authuser_path("/app", 2) == "/u/2/app"
        assert with_authuser_path("/u/2/app", 2) == "/u/2/app"
        assert with_authuser_path("/u/1/app", 2) == "/u/2/app"
        assert with_authuser_path("/u/1", 2) == "/u/2"
        assert with_authuser_path("/app", 0) == "/app"
        assert with_authuser_path("/u/2/app", 0) == "/app"
        assert with_authuser_path("/u/2", 0) == "/"
        assert with_authuser_path("/app", -1) == "/app"

    def test_authuser_app_path_builds_account_scoped_app_paths(self):
        assert authuser_app_path(0) == "/app"
        assert authuser_app_path(0, "c_abc") == "/app/c_abc"
        assert authuser_app_path(2) == "/u/2/app"
        assert authuser_app_path(2, "c_abc") == "/u/2/app/c_abc"

    def test_with_authuser_query_preserves_and_replaces_authuser(self):
        assert (
            with_authuser_query(
                "https://push.clients6.google.com/upload/?upload_schema=agent_skills", 2
            )
            == "https://push.clients6.google.com/upload/?upload_schema=agent_skills&authuser=2"
        )
        assert (
            with_authuser_query(
                "https://push.clients6.google.com/upload/?upload_schema=agent_skills&authuser=1",
                2,
            )
            == "https://push.clients6.google.com/upload/?upload_schema=agent_skills&authuser=2"
        )
        original = "https://push.clients6.google.com/upload/?upload_schema=agent_skills"
        assert with_authuser_query(original, 0) == original
        assert with_authuser_query(original, -1) == original
        assert (
            with_authuser_query(
                "https://push.clients6.google.com/upload/?upload_schema=agent_skills&authuser=1",
                0,
            )
            == "https://push.clients6.google.com/upload/?upload_schema=agent_skills"
        )
