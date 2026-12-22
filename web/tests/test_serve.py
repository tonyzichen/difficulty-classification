"""验证命令行启动配置及环境变量兼容性。"""

import os
import unittest
from unittest.mock import patch

from web.serve import main


class ServeTests(unittest.TestCase):
    def start(self, args, env):
        with patch.dict(os.environ, env, clear=True):
            with patch("web.serve.create_app", return_value="test-app") as create:
                with patch("web.serve.uvicorn.run") as run:
                    main(args)
        return create.call_args.args[0], run

    def test_cli_token_and_port_override_environment_before_validation(self):
        settings, run = self.start(["--token", "cli-secret", "--port", "8002"], {
            "DIFFICULTY_TOKEN": "", "DIFFICULTY_PORT": "invalid",
        })
        self.assertEqual(settings.token, "cli-secret")
        self.assertEqual(settings.port, 8002)
        run.assert_called_once_with("test-app", host="127.0.0.1", port=8002, workers=1,
                                    access_log=False, proxy_headers=False)

    def test_environment_remains_supported(self):
        settings, _ = self.start([], {"DIFFICULTY_TOKEN": "env-secret", "DIFFICULTY_PORT": "8003"})
        self.assertEqual(settings.token, "env-secret")
        self.assertEqual(settings.port, 8003)

    def test_cli_token_without_environment_and_default_port(self):
        settings, _ = self.start(["--token", "cli-secret"], {})
        self.assertEqual(settings.token, "cli-secret")
        self.assertEqual(settings.port, 8000)

    def test_invalid_port_does_not_start_server(self):
        with patch.dict(os.environ, {}, clear=True), patch("web.serve.uvicorn.run") as run:
            with self.assertRaises(SystemExit):
                main(["--token", "cli-secret", "--port", "65536"])
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
