import logging
import sys
from pathlib import Path

_NODE_ROOT = Path(__file__).resolve().parent
if str(_NODE_ROOT) not in sys.path:
    sys.path.insert(0, str(_NODE_ROOT))

from python.comfyui_bridge import get_stats, install, reset_stats

_logger = logging.getLogger("comfyui_sm89_mflash_engine")
install()


class SM89PTXEngineStatsNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("stats_json",)
    FUNCTION = "report"
    CATEGORY = "advanced/acceleration"

    def report(self):
        import json

        return (json.dumps(get_stats(), ensure_ascii=False, indent=2),)


NODE_CLASS_MAPPINGS = {
    "SM89PTXEngineStats": SM89PTXEngineStatsNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SM89PTXEngineStats": "SM89 PTX + MFlashKV Engine Stats",
}

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "get_stats",
    "reset_stats",
]

try:
    from aiohttp import web
    from server import PromptServer

    @PromptServer.instance.routes.get("/sm89/stats")
    async def _sm89_stats(request):
        data = dict(get_stats())
        try:
            from python import direct_io

            data.update({"direct_io_" + k: v for k, v in direct_io.STATS.items()})
        except Exception:
            pass
        return web.json_response(data)

except Exception:
    pass
