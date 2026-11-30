import logging
import os
import unittest
from unittest.mock import AsyncMock, patch

from curl_cffi.requests.exceptions import HTTPError

from gemini_webapi import AuthError, GeminiClient, GeneratedImage, logger, set_log_level
from gemini_webapi.constants import AccountStatus

logging.getLogger("asyncio").setLevel(logging.ERROR)
set_log_level("DEBUG")


class TestGeminiClient(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        cookies: str | dict[str, str] = os.getenv("GEMINI_COOKIES") or {
            name: value
            for name, value in {
                "__Secure-1PSID": os.getenv("SECURE_1PSID", ""),
                "__Secure-1PSIDTS": os.getenv("SECURE_1PSIDTS", ""),
            }.items()
            if value
        }
        self.geminiclient = GeminiClient(cookies=cookies or None, verify=False)

        try:
            await self.geminiclient.init(auto_refresh=False, verbose=True, watchdog_timeout=450)
        except AuthError:
            self.skipTest("Test was skipped due to invalid cookies")

        if self.geminiclient.account_status != AccountStatus.AVAILABLE:
            # Initialization no longer fails without usable cookies - it falls back to a guest
            # session, which has no history, no uploads and no model choice, so every test here
            # would fail for the wrong reason
            self.skipTest(
                f"No usable account: {self.geminiclient.account_status.name} - "
                f"{self.geminiclient.account_status.description}"
            )

    async def asyncTearDown(self):
        await self.geminiclient.close()

    async def test_save_web_image(self):
        response = await self.geminiclient.generate_content(
            "Show me some pictures of random subjects"
        )
        assert response.images
        for image in response.images:
            try:
                await image.save(verbose=True)
            except HTTPError as e:
                logger.warning(e)

    async def test_save_generated_image(self):
        response = await self.geminiclient.generate_content(
            "Design an application icon for an AI web app. Make it simple and modern."
        )
        assert response.images

        image = response.images[0]
        if isinstance(image, GeneratedImage):
            original_url = image.url

            await image.save(verbose=True, full_size=False)
            await image.save(verbose=True, full_size=True)
            assert "=s2048-rj" not in image.url, (
                "Test failed: Fallback occurred despite expecting RPC success."
            )

            image.url = original_url

            with patch.object(
                self.geminiclient, "_get_full_size_image", new_callable=AsyncMock
            ) as mock_rpc:
                mock_rpc.side_effect = Exception("Simulated RPC failure for testing")
                await image.save(verbose=True, full_size=True)
                assert "=s2048-rj" in image.url, (
                    "Test failed: Expected fallback to =s2048-rj but did not happen."
                )

    async def test_save_image_to_image(self):
        response = await self.geminiclient.generate_content(
            "Design an application icon based on the provided image. Make it simple and modern.",
            files=["assets/favicon.png"],
        )
        assert response.images
        for image in response.images:
            if isinstance(image, GeneratedImage):
                await image.save(verbose=True, full_size=True)
            else:
                await image.save(verbose=True)


if __name__ == "__main__":
    unittest.main()
