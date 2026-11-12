import asyncio,sys,json,time,psutil,re
from pathlib import Path
from playwright.async_api import async_playwright
CAMP=Path(__file__).resolve().parent
async def patch(page, number):
    await page.keyboard.press('Escape')
    # Interrupt twice: the first exits the progress loop; the second releases
    # ThreadPoolExecutor's join. The resumed cell terminates only its R workers.
    cell=page.locator('.cell.code').nth(1)
    await cell.scroll_into_view_if_needed()
    if await page.locator('.cell.code.running').count():
        for _ in range(2):
            await page.keyboard.press('Control+m')
            await page.keyboard.press('i')
            await asyncio.sleep(1)
        await asyncio.sleep(2)
    cell=page.locator('.cell.code').nth(1)
    await cell.scroll_into_view_if_needed()
    exact=await cell.evaluate('(cell,code)=>{const editor=monaco.editor.getEditors().find(e=>e.getDomNode()?.closest(".cell")===cell); if(!editor)throw Error("Missing cell editor"); editor.getModel().setValue(code); editor.focus(); return editor.getModel().getValue()===code;}', (CAMP/'resume_optimized_cell.py').read_text())
    assert exact
    await page.keyboard.press('Control+F10')
    print('RESUMED',number,page.url,flush=True)
async def main():
    wanted={int(s) for s in sys.argv[1:]} if len(sys.argv)>1 else set(range(1,31))
    async with async_playwright() as pw:
        browser=await pw.chromium.connect_over_cdp('http://127.0.0.1:9223')
        for page in browser.contexts[0].pages:
            title=await page.title()
            for number in wanted:
                if f'_{number:02}.ipynb' in title:
                    body=await page.locator('body').inner_text()
                    running=await page.locator('.cell.code.running').count()
                    if re.search(r'OPTIMIZED RESUME \d+',body) and running:
                        print('ALREADY OPTIMIZED',number,flush=True)
                        break
                    if psutil.virtual_memory().available < 7.5*1024**3:
                        for gcpage in browser.contexts[0].pages:
                            session=await browser.contexts[0].new_cdp_session(gcpage)
                            await session.send('HeapProfiler.collectGarbage');await session.detach()
                    try:
                        await patch(page,number)
                        session=await browser.contexts[0].new_cdp_session(page)
                        await session.send('HeapProfiler.collectGarbage');await session.detach()
                    except Exception as e:
                        print('ROLLOUT ERROR',number,str(e)[:300],flush=True)
                    await asyncio.sleep(1.5)
                    break
        await browser.close()
asyncio.run(main())
