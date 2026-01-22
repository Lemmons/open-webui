import asyncio
from typing import Optional
from contextlib import AsyncExitStack

import anyio
import httpx
from loguru import logger as log

from mcp import ClientSession
from mcp.client.auth import OAuthClientProvider, TokenStorage
from mcp.client.streamable_http import streamablehttp_client
from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthToken


class MCPOAuthRequiredException(Exception):
    """Exception raised when MCP server requires OAuth authentication"""
    def __init__(self, message: str, www_authenticate_header: Optional[str] = None):
        super().__init__(message)
        self.www_authenticate_header = www_authenticate_header


class MCPClient:
    def __init__(self):
        self.session: Optional[ClientSession] = None
        self.exit_stack = None

    async def connect(self, url: str, headers: Optional[dict] = None):
        async with AsyncExitStack() as exit_stack:
            try:
                self._streams_context = streamablehttp_client(url, headers=headers)

                transport = await exit_stack.enter_async_context(self._streams_context)
                read_stream, write_stream, _ = transport

                self._session_context = ClientSession(
                    read_stream, write_stream
                )  # pylint: disable=W0201

                self.session = await exit_stack.enter_async_context(
                    self._session_context
                )
                with anyio.fail_after(10):
                    await self.session.initialize()
                self.exit_stack = exit_stack.pop_all()
            except httpx.HTTPStatusError as e:
                await asyncio.shield(self.disconnect())
                # Check if this is a 401 OAuth challenge
                if e.response.status_code == 401:
                    www_authenticate = e.response.headers.get("WWW-Authenticate", "")
                    if "Bearer" in www_authenticate or "OAuth" in www_authenticate:
                        raise MCPOAuthRequiredException(
                            f"MCP server requires OAuth authentication: {url}",
                            www_authenticate_header=www_authenticate
                        ) from e
                raise e
            except Exception as e:
                await asyncio.shield(self.disconnect())

                log.debug(f"MCP connection exception: {type(e).__name__}: {e}")

                # Check multiple ways the exception might contain 401 OAuth information
                www_authenticate = None
                is_401 = False

                # Check if the exception has a direct __cause__ that's an HTTPStatusError
                if hasattr(e, '__cause__') and isinstance(e.__cause__, httpx.HTTPStatusError):
                    log.debug(f"Found HTTPStatusError in __cause__: {e.__cause__.response.status_code}")
                    if e.__cause__.response.status_code == 401:
                        is_401 = True
                        www_authenticate = e.__cause__.response.headers.get("WWW-Authenticate", "")

                # Check if the exception has a response attribute (some libraries add this)
                elif hasattr(e, 'response') and hasattr(e.response, 'status_code'):
                    log.debug(f"Found response attribute with status: {e.response.status_code}")
                    if e.response.status_code == 401:
                        is_401 = True
                        www_authenticate = e.response.headers.get("WWW-Authenticate", "")

                # Check exception chain for any HTTPStatusError with 401
                elif hasattr(e, '__context__') and isinstance(e.__context__, httpx.HTTPStatusError):
                    log.debug(f"Found HTTPStatusError in __context__: {e.__context__.response.status_code}")
                    if e.__context__.response.status_code == 401:
                        is_401 = True
                        www_authenticate = e.__context__.response.headers.get("WWW-Authenticate", "")

                # Check if error message contains 401 and authentication-related keywords
                elif "401" in str(e) and ("Unauthorized" in str(e) or "Authentication" in str(e) or "Bearer" in str(e)):
                    log.debug("Detected 401 from error message")
                    is_401 = True
                    # Try to extract www-authenticate from error message if possible
                    error_str = str(e)
                    if "www-authenticate" in error_str.lower():
                        www_authenticate = error_str

                if is_401:
                    log.debug(f"Detected 401 OAuth requirement, www_authenticate: {www_authenticate}")
                    if www_authenticate and ("Bearer" in www_authenticate or "OAuth" in www_authenticate):
                        log.info(f"Raising MCPOAuthRequiredException for {url}")
                        raise MCPOAuthRequiredException(
                            f"MCP server requires OAuth authentication: {url}",
                            www_authenticate_header=www_authenticate
                        ) from e

                raise e

    async def list_tool_specs(self) -> Optional[dict]:
        if not self.session:
            raise RuntimeError("MCP client is not connected.")

        result = await self.session.list_tools()
        tools = result.tools

        tool_specs = []
        for tool in tools:
            name = tool.name
            description = tool.description

            inputSchema = tool.inputSchema

            # TODO: handle outputSchema if needed
            outputSchema = getattr(tool, "outputSchema", None)

            tool_specs.append(
                {"name": name, "description": description, "parameters": inputSchema}
            )

        return tool_specs

    async def call_tool(
        self, function_name: str, function_args: dict
    ) -> Optional[dict]:
        if not self.session:
            raise RuntimeError("MCP client is not connected.")

        result = await self.session.call_tool(function_name, function_args)
        if not result:
            raise Exception("No result returned from MCP tool call.")

        result_dict = result.model_dump(mode="json")
        result_content = result_dict.get("content", {})

        if result.isError:
            raise Exception(result_content)
        else:
            return result_content

    async def list_resources(self, cursor: Optional[str] = None) -> Optional[dict]:
        if not self.session:
            raise RuntimeError("MCP client is not connected.")

        result = await self.session.list_resources(cursor=cursor)
        if not result:
            raise Exception("No result returned from MCP list_resources call.")

        result_dict = result.model_dump()
        resources = result_dict.get("resources", [])

        return resources

    async def read_resource(self, uri: str) -> Optional[dict]:
        if not self.session:
            raise RuntimeError("MCP client is not connected.")

        result = await self.session.read_resource(uri)
        if not result:
            raise Exception("No result returned from MCP read_resource call.")
        result_dict = result.model_dump()

        return result_dict

    async def disconnect(self):
        # Clean up and close the session
        if self.exit_stack:
            await self.exit_stack.aclose()

    async def __aenter__(self):
        await self.exit_stack.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        await self.exit_stack.__aexit__(exc_type, exc_value, traceback)
        await self.disconnect()
