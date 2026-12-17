"""Server-side template and chart checks. No CUDA, training or browser needed."""
import json
import shutil
import subprocess
import unittest
import xml.etree.ElementTree as ET

from optimization_view import MARKER, TEMPLATE, render


class ViewTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(render({'studies': []}), TEMPLATE.read_text(encoding='utf-8'))
        self.assertIn('尚无服务器结果', render({'studies': []}))
        with self.assertRaises(ValueError):
            render({'studies': [{}], 'value': float('nan')})
        with self.assertRaises(ValueError):
            render({'studies': {}})

    def test_inert_payload(self):
        marker = '</script><script>BAD()</script>&'
        data = {'studies': [{'stage': 'opt_ppo', 'trials': [], 'note': marker}]}
        html = render(data)
        self.assertEqual(html, render(data))
        self.assertNotIn(marker, html)
        self.assertNotIn(MARKER, html)
        encoded = html.split('id="study-data">', 1)[1].split('</script>', 1)[0]
        self.assertEqual(json.loads(encoded), data)

    @unittest.skipUnless(shutil.which('node'), 'Optional JS checks need Node.js')
    def test_vector_primitives(self):
        # Run trusted plotting code only, with in-memory fixtures and an empty document.
        source = render({'studies': []}).split('<script>')[1].split('</script>')[0]
        subprocess.run(['node', '--check'], input=source, text=True, check=True)
        definitions = source.split("put('tabs',", 1)[0]
        checks = r"""
const assert=require('assert');
const a={tag:'A',seed:101,ok:true,feasible:true,seconds:8,energy_j:10,upload_mib:100,
         rate:16,transitions:128,updates:32,margins:{cpu:0,vram:.2,link:.1}};
const b={...a,tag:'B',energy_j:20,seconds:4,rate:32};
const c={...a,tag:'C',energy_j:11};
const d={...a,tag:'D',seconds:2,rate:64,feasible:false};
const history={cbo:[a,b],ucb:[c,d]};
assert.deepStrictEqual([...frontier([a,b,c,d])],['A','B']);
const pairs=paired(['fixed','cbo'],{fixed:[a],cbo:[b,{...b,seed:102}]},'fixed');
assert.strictEqual(pairs[1].gain,100);
assert.strictEqual(pairs[1].n,1);
assert.strictEqual(pairs[1].sd,null);
const windows=[
 {window:1,start_s:0,end_s:2,window_s:2,layout:'121',next_layout:'112',decision_s:.001,
  switch_s:.02,estimate_a_s:1.9,estimate_b_s:1.7,phase:'helper_delay'},
 {window:2,start_s:2.023,end_s:5,window_s:2.977,layout:'112',next_layout:'112',
  decision_s:.001,switch_s:0,phase:'clear'}];
const docs=[
 progress('A & B',history,2,'test'),slackPlot('test',history,2),
 scatter('test',[a,b,c,d],'energy_j',frontier([a,b,c,d])),
 comparePlot('test',pairs,'fixed'),schedule('test',{seconds:5.1},windows),forecast('test',windows)];
assert.strictEqual(progress('test',{cbo:[d]},1,'test'),'');
assert.strictEqual(schedule('test',{},[]),'');
assert(!docs.some(x=>/NaN|Infinity|undefined/.test(x)));
console.log(JSON.stringify(docs));
"""
        result = subprocess.run(
            ['node'], text=True, capture_output=True, check=True,
            input="const document={getElementById:()=>({textContent:'{}'})};\n"+definitions+checks)
        for svg in json.loads(result.stdout):
            self.assertEqual(ET.fromstring(svg).tag, '{http://www.w3.org/2000/svg}svg')


if __name__ == '__main__':
    unittest.main()
