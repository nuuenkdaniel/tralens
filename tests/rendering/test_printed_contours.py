import unittest

import cv2
import numpy as np

from tralens.rendering.printed_contours import colored_title, vertical_continuations, vertical_ellipsis, pale_speedline


class HollowEffectTests(unittest.TestCase):
    def test_faint_ellipsis_requires_three_aligned_supported_dots(self):
        crop=np.full((100,40,3),240,np.uint8)
        for y in (68,78,88):
            cv2.circle(crop,(15,y),3,(120,119,118),1)
        cv2.line(crop,(32,41),(28,96),(72,61,78),2)
        probability=np.zeros(crop.shape[:2],np.uint8)
        probability[60:,8:22]=250
        ink=vertical_ellipsis(crop,probability)
        self.assertEqual(int(ink.sum()),np.count_nonzero(crop[:,8:22,0]<150))
        probability[83:]=0
        self.assertFalse(vertical_ellipsis(crop,probability).any())

    def test_long_white_art_line_survives_a_crossing_letter(self):
        crop=np.full((170,90,3),(50,65,60),np.uint8)
        own=np.zeros(crop.shape[:2],bool)
        own[5:165,20:63]=True
        cv2.line(crop,(40,0),(40,169),(255,255,255),1)
        for y in (50,80,115):
            cv2.line(crop,(27,y),(53,y),(255,255,255),3)
        commit,full=pale_speedline(crop,own,np.zeros_like(own))
        self.assertTrue(full[80,40])
        self.assertFalse(commit[80,40])
        self.assertTrue(commit[80,32])

    def test_colored_title_keeps_unrelated_ink_and_protected_print(self):
        paper = np.full((90,200,3),(254,225,192),np.uint8)
        ink=(255,145,10)
        for x in (18,58,98,138):
            cv2.rectangle(paper,(x-3,16),(x+22,68),(48,38,25),-1)
            cv2.rectangle(paper,(x-1,14),(x+20,65),(255,245,206),-1)
            cv2.rectangle(paper,(x,16),(x+16,61),ink,-1)
        paper[70:81,179:184]=(43,37,73)
        paper[34:45,19:24]=(27,35,39)
        protected=np.zeros(paper.shape[:2],bool)
        protected[34:45,19:24]=True
        hue=int(cv2.cvtColor(np.uint8([[ink]]),cv2.COLOR_RGB2HSV)[0,0,0])
        mask,plate,color = colored_title(paper,np.ones_like(protected),protected,hue)
        self.assertEqual(color,list(ink))
        self.assertTrue(mask[30,61])
        self.assertTrue(np.array_equal(plate[30,61],paper[1,1]))
        self.assertFalse(mask[protected].any())
        self.assertTrue(np.array_equal(plate[70:81,179:184],paper[70:81,179:184]))
        self.assertIsNone(colored_title(paper,np.ones_like(protected),protected,(hue+90)%180))

    def test_title_art_repair_uses_only_ink_gaps_beside_visible_art(self):
        from tralens.rendering.printed_contours import cover_art_under_title
        stock=np.array([247,226,202])
        image=np.full((150,260,3),stock,np.uint8)
        mask=np.zeros(image.shape[:2],bool)
        mask[20:115,35:59]=True
        mask[20:115,155:179]=True
        protected=np.zeros_like(mask)
        self.assertIsNone(cover_art_under_title(image,mask,protected,stock))
        image[80:,:]=(74,45,30)
        image[mask]=(245,140,0)
        gap=cover_art_under_title(image,mask,protected,stock)
        self.assertTrue(gap[100,165])
        self.assertFalse(gap[30,165])
        self.assertFalse((gap&~mask).any())

    def test_interrupted_rule_needs_matching_ink_on_both_sides(self):
        crop = np.full((80,60,3),255,np.uint8)
        crop[:27,25] = 50
        crop[51:,25] = 55
        hidden = np.zeros(crop.shape[:2],bool)
        hidden[30:48,18:34] = True
        protected = np.zeros_like(hidden)
        protected[40,25] = True
        strokes,tones = vertical_continuations(crop,hidden,protected)
        self.assertTrue(strokes[35,25])
        self.assertFalse(strokes[40,25])
        self.assertTrue(np.all((tones[strokes]>=50)&(tones[strokes]<=55)))
        crop[51:,25] = 255
        self.assertFalse(vertical_continuations(crop,hidden,protected)[0].any())

    def test_caption_initial_requires_matching_print_and_spares_other_ink(self):
        from tralens.rendering.printed_contours import caption_initial

        paper = np.full((45, 110, 3), 255, np.uint8)
        ink = (95, 52, 112)
        paper[10:27, 10:15] = ink
        paper[10:14, 10:25] = ink
        paper[24:30, 23:30] = (30, 105, 67)
        for x in (42, 54, 67):
            paper[13:23, x:x+3] = ink
        probability = np.zeros(paper.shape[:2], np.uint8)
        probability[:, 40:75] = 180
        protected = np.zeros(paper.shape[:2], bool)
        detections = [
            dict(text='日', confidence=.95, polygon=[[6,6],[31,6],[31,31],[6,31]]),
            dict(text='月天地', confidence=.92, polygon=[[38,8],[77,8],[77,28],[38,28]]),
        ]
        def mask():
            return caption_initial(paper, (0, 0), probability, detections, protected, probability != 0)
        self.assertTrue(mask()[12,12])
        self.assertFalse(mask()[24:30,23:30].any())
        probability.fill(0)
        self.assertIsNone(mask())
