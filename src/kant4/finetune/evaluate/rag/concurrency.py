import asyncio
from collections.abc import Awaitable, Callable, Sequence


async def map_with_limit[ItemT, ResultT](
    items: Sequence[ItemT],
    limit: int,
    worker: Callable[[ItemT], Awaitable[ResultT]],
) -> list[ResultT]:
    semaphore = asyncio.Semaphore(limit)

    async def run_one(item: ItemT) -> ResultT:
        async with semaphore:
            return await worker(item)

    return list(await asyncio.gather(*(run_one(item) for item in items)))
