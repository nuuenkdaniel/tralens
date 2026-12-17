import unittest

import numpy as np
from PIL import Image, ImageDraw

from tralens.rendering import balloon_relettering as lettering
from .font_fixture import synthetic_font


class WholeBalloonLetteringTests(unittest.TestCase):
    def setUp(self):
        self.page = Image.new('RGB', (260,240), '#867baa')
        draw = ImageDraw.Draw(self.page)
        draw.ellipse((28,18,232,222), fill='white', outline='black', width=3)
        self.raw = [
            dict(source_id=1, polygon=[[161,57],[178,57],[178,153],[161,153]], selected_text='入口', confidence=.99),
            dict(source_id=2, polygon=[[110,38],[142,38],[142,201],[110,201]], selected_text='Mira', confidence=.99),
        ]
        for y in range(46,192,20):
            draw.rectangle((118,y,127,y+10), fill='#101010')
        self.clean = self.page.copy()
        draw.rectangle((166,84,170,108), fill='black')
        self.text = Image.new('RGBA', self.page.size)
        self.old = [160,60,177,136]
        for y in (60,92,125):
            ImageDraw.Draw(self.text).rectangle((160,y,176,y+10), fill='black')
        self.erase = np.zeros((240,260), bool)
        self.erase[84:109,166:171] = True
        self.layout = np.asarray(self.text.getchannel('A'))!=0
        self.rows = [
            dict(unit_id='a', status='automatic_composed', binding={'member_ids':[1], 'text':'Arrivals'},
                 layout={'ink_bounds':self.old, 'size':32, 'lines':['A','rri','vals']}),
            dict(unit_id='b', status='skipped', original_label_retained=True),
        ]
        self.records = [
            dict(unit={'unit_id':'a','member_ids':[1],'order':[1]},luna_page_order=2),
            dict(unit={'unit_id':'b','member_ids':[2],'order':[2]},luna_page_order=3,
                 luna_decision={'source':'Mira','category':'already_english'}),
        ]
        self.font = synthetic_font()
        self.rows[0]['reconstruction'] = {'bounds':[0,0,*self.page.size]}
        self.artifacts = {'recovery-000-text.png':self.text.copy()}

    def place(self, **style):
        return lettering.place(self.page,self.clean,self.text,self.erase,self.layout,self.rows,
                               self.records,self.raw,lambda row:(self.font,set(range(32,127))),style,artifacts=self.artifacts)

    def test_whole_words_and_retained_neighbor_fit_without_touching_border(self):
        self.assertEqual(self.place(), 1)
        self.assertEqual(self.rows[0]['layout']['lines'], ['Arrivals'])
        self.assertGreaterEqual(self.rows[0]['layout']['size'], 32)
        self.assertEqual(self.rows[1]['relettered_original']['text'], 'Mira')
        self.assertTrue(np.asarray(self.clean)[46:56,118:127].min()==255)
        self.assertLessEqual(self.rows[0]['layout']['ink_bounds'][3], self.rows[1]['layout']['ink_bounds'][1])
        alpha = np.asarray(self.text.getchannel('A')) != 0
        self.assertFalse((alpha & ~self.layout).any())
        outside = np.asarray(self.page).min(2)<160
        outside[35:204,108:144] = False
        outside[84:109,166:171] = False
        self.assertFalse((alpha & outside).any())
        np.testing.assert_array_equal(np.asarray(self.clean)[~self.erase],np.asarray(self.page)[~self.erase])
        for item in self.rows:
            info = item['layout']
            tile = self.artifacts[info['text_artifact']]
            self.assertEqual(tuple(info['page_tile_offset']), tuple(info['ink_bounds'][:2]))
            self.assertEqual(tile.tobytes(), self.text.crop(info['ink_bounds']).tobytes())
        self.assertEqual(self.place(), 0)

    def test_translated_columns_can_share_the_balloon_only_with_owned_tiles(self):
        draw = ImageDraw.Draw(self.clean)
        draw.rectangle((118,46,127,191), fill="white")
        self.erase[46:192,118:128] = True
        neighbor = Image.new('RGBA', self.page.size)
        ImageDraw.Draw(neighbor).rectangle((85,108,144,128), fill='black')
        self.text.alpha_composite(neighbor)
        self.layout |= np.asarray(neighbor.getchannel('A')) != 0
        self.rows[1] = dict(unit_id='b', status='automatic_composed',
            binding={'member_ids':[2], 'text':'Mira'},
            reconstruction={'bounds':[0,0,*self.page.size]},
            layout={'ink_bounds':[85,108,145,129], 'size':32, 'lines':['Mira']})
        before = self.text.tobytes()
        self.assertEqual(self.place(), 0)
        self.assertEqual(self.text.tobytes(), before)
        self.artifacts['recovery-001-text.png'] = neighbor
        self.assertEqual(self.place(), 1)
        self.assertEqual([r['layout']['lines'] for r in self.rows], [['Arrivals'], ['Mira']])
        self.assertLess(self.rows[0]['layout']['ink_bounds'][3], self.rows[1]['layout']['ink_bounds'][1])
        self.assertNotIn('relettered_original',self.rows[1])
        np.testing.assert_array_equal(self.layout,np.asarray(self.text.getchannel('A')) != 0)

    def test_split_word_shares_only_transparent_corners_with_the_next_line(self):
        self.rows[0]['layout']['lines'] = ['Arri', 'vals']
        ImageDraw.Draw(self.clean).rectangle((118,46,127,191), fill='white')
        neighbor = Image.new('RGBA', self.page.size)
        ImageDraw.Draw(neighbor).rectangle((98,108,161,118), fill='black')
        self.text.alpha_composite(neighbor)
        self.layout |= np.asarray(neighbor.getchannel('A')) != 0
        self.rows[1] = dict(unit_id='b', status='automatic_composed',
            binding={'member_ids':[2], 'text':'Mira'},
            reconstruction={'bounds':[0,0,*self.page.size]},
            layout={'ink_bounds':[98,108,162,119], 'size':32, 'lines':['Mira']})
        self.artifacts['recovery-001-text.png'] = neighbor
        self.assertEqual(self.place(), 1)
        self.assertEqual([r['layout']['lines'] for r in self.rows], [['Arrivals'], ['Mira']])
        np.testing.assert_array_equal(self.layout, np.asarray(self.text.getchannel('A')) != 0)

    def test_unknown_or_touching_ink_preserved(self):
        for scenario in ('unconfirmed','crossing','overlapping','sequence','unknown_alpha','overpaint','missing_tile','rotation'):
            with self.subTest(scenario=scenario):
                self.setUp()
                if scenario=='unconfirmed':
                    self.records[1]['luna_decision']['source'] = 'Miri'
                elif scenario=='crossing':
                    for image in (self.clean,self.page):
                        ImageDraw.Draw(image).line([(120,91),(101,91)], fill='black')
                elif scenario=='overlapping':
                    self.rows.append(dict(unit_id='extra', layout={'ink_bounds':[144,80,163,88]}))
                elif scenario=='sequence':
                    self.records[1]['luna_page_order'] = 5
                elif scenario=='unknown_alpha':
                    ImageDraw.Draw(self.text).point((166,84), fill='black')
                elif scenario=='overpaint':
                    ImageDraw.Draw(self.text).point((166,60), fill='white')
                elif scenario=='missing_tile':
                    self.artifacts.clear()
                else:
                    self.rows[0]['source_rotation'] = 32
                before = self.clean.tobytes(),self.text.tobytes(),self.erase.copy()
                self.assertEqual(self.place(), 0)
                self.assertEqual((self.clean.tobytes(),self.text.tobytes()),before[:2])
                np.testing.assert_array_equal(self.erase,before[2])

    def test_keep_existing_english_when_whole_word_fits_elsewhere(self):
        self.rows[0]['binding']['text']='Way'
        self.rows[0]['layout']['lines']=['W','a','y']
        before = self.clean.tobytes()
        self.assertEqual(self.place(max_size=32), 1)
        self.assertEqual(self.rows[0]['layout']['size'], 32)
        self.assertEqual(self.clean.tobytes(), before)
        self.assertNotIn('relettered_original',self.rows[1])
        self.assertEqual(self.rows[0]['layout']['lines'], ['Way'])
