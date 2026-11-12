"""Record live progress and release completed notebook tabs after ZIP receipt."""
import asyncio
import json
from pathlib import Path
import re
import time

from playwright.async_api import async_playwright

CAMP=Path(__file__).resolve().parent


async def main():
    async with async_playwright() as pw:
        browser=await pw.chromium.connect_over_cdp('http://127.0.0.1:9223')
        records={}
        while True:
            for page in browser.contexts[0].pages[:]:
                title=await page.title()
                match=re.search(r'DoubleML_pretrend_subgroups_(\d+)', title)
                if not match:
                    continue
                number=int(match[1])
                body=await page.locator('body').inner_text()
                progress=re.findall(r'PROGRESS (\d+) / (\d+) fit checkpoints', body)
                complete=re.findall(r'FIT STATUS (\d+) / (\d+) missing (\d+)', body)
                row=dict(shard=number,url=page.url,time=time.time(),
                         completed=int(progress[-1][0]) if progress else 0,
                         expected=int(progress[-1][1]) if progress else None,
                         status='running')
                if complete:
                    row.update(completed=int(complete[-1][0]),expected=int(complete[-1][1]),missing=int(complete[-1][2]))
                    row['status']='complete' if row['missing']==0 else 'partial'
                    archives=list(Path('/home/hugo/Downloads').glob(f'DoubleML_pretrend_subgroups_{number:02}_results*.zip'))
                    if archives and not any(p.suffix=='.crdownload' for p in archives):
                        row['downloaded']=[str(p) for p in archives]
                        # This closes only finished campaign tabs with a received ZIP.
                        # Running notebooks and unrelated Chrome/Chromium tabs stay open.
                        await page.close()
                        row['tab_closed']=True
                records[number]=row
            (CAMP/'fleet_progress.json').write_text(json.dumps(list(records.values()),indent=2)+'\n')
            total=sum(r['completed'] for r in records.values())
            done=sum(r['status']=='complete' and bool(r.get('downloaded')) for r in records.values())
            print(f'Cloud fits {total}/12800; received notebooks {done}/30',flush=True)
            if done==30:
                break
            await asyncio.sleep(30)
        await browser.close()


if __name__=='__main__':
    asyncio.run(main())
