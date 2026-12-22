"""在项目根目录运行 python -m web.serve。"""

import argparse
import logging

import uvicorn

from web.app import create_app
from web.config import Settings


def main(argv=None):
    parser = argparse.ArgumentParser(description="启动智卷有方难度推理 HTTP 服务")
    parser.add_argument("--token", help="Bearer 鉴权密钥，优先于 DIFFICULTY_TOKEN")
    parser.add_argument("--port", type=int, help="监听端口，优先于 DIFFICULTY_PORT（默认 8000）")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        settings = Settings.from_env(token=args.token, port=args.port)
    except ValueError as error:
        raise SystemExit(f"服务配置无效：{error}") from None
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, workers=1,
                access_log=False, proxy_headers=False)


if __name__ == "__main__":
    main()
