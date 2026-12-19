import math
import statistics

import cv2
import numpy as np
from sklearn.cluster import DBSCAN

from .types import Text_Box, Text_Group


def separate_vertical_headings(groups):
    """A wide gutter and a change of type size can divide a heading from body copy."""
    result = []
    for group in groups:
        boxes = sorted(group.group, key=lambda box: -box.bbox[0])
        if group.direction != 'vertical' or group.method != 'geometry_fallback' or len(boxes) < 3:
            result.append(group)
            continue
        widths = [max(1, box.bbox[2]-box.bbox[0]) for box in boxes]
        cuts = []
        for index in range(1,len(boxes)):
            a,b = widths[index-1:index+1]
            gap = boxes[index-1].bbox[0]-boxes[index].bbox[2]
            if gap < min(a,b) or max(a,b) < 1.3*min(a,b):
                continue
            # Corroborate the larger font with a second, closely spaced column.
            large = index-1 if a>b else index
            neighbor = large-1 if a>b else large+1
            if not 0 <= neighbor < len(boxes):
                continue
            left,right = sorted((boxes[large].bbox,boxes[neighbor].bbox))
            if (min(left[3],right[3])-max(left[1],right[1]) >= 3*widths[large]
                    and abs(widths[neighbor]/widths[large]-1) <= .2
                    and right[0]-left[2] <= .4*widths[large]):
                cuts.append(index)
        if not cuts:
            result.append(group)
            continue
        for left,right in zip([0,*cuts],[*cuts,len(boxes)]):
            result.append(Text_Group(boxes[left:right],method='separate_vertical_heading',direction='vertical'))
    return result


def aligned_dialogue_rows(boxes, pixels, *, reverse=False):
    """Centered print or a right-aligned quotation on uninterrupted paper."""
    if pixels is None or not 2 <= len(boxes) <= 6:
        return False
    ordered = sorted(boxes, key=lambda box: box.bbox[1])
    # A centered exclamation or question can be a separate address or reply.
    # Do not extend the usual distance rule across a sentence boundary.
    if any(box.text.rstrip().endswith(('!', '！', '?', '？', '。')) for box in ordered[:-1]):
        return False
    rows = [box.bbox for box in ordered]
    heights = [b-y for x,y,r,b in rows]
    scale = min(heights)
    if scale < 6 or max(heights) > 1.35*scale:
        return False
    centers = [(x+r)/2 for x,y,r,b in rows]
    if max(centers)-min(centers) > .45*scale:
        ends = [r for x,y,r,b in rows]
        text = ''.join(box.text.strip() for box in ordered)
        if (max(ends)-min(ends) > .5*scale or not any(
                text.startswith(left) and text.endswith(right) and text.count(left)==text.count(right)==1
                for left,right in (('「','」'),('『','』')))):
            return False
    min_width = 2 * scale if reverse and len(rows) >= 3 else 2.5 * scale
    for x,y,r,b in rows:
        if r-x < min_width or not (0 <= x < r <= pixels.shape[1] and 0 <= y < b <= pixels.shape[0]):
            return False
    for upper, lower in zip(rows, rows[1:]):
        gap = lower[1]-upper[3]
        if not 2 <= gap <= .55*scale:
            return False
        seam = pixels[upper[3]+1:lower[1], max(upper[0],lower[0]):min(upper[2],lower[2])]
        if not seam.size or np.mean(seam.max(axis=2) <= 12 if reverse else seam.min(axis=2) >= 244) < .98:
            return False
    return True


class GroupingMixin:
    def _calc_edge_dist(self, box1: Text_Box, box2: Text_Box):
        b1 = box1.bbox
        b2 = box2.bbox

        dx = max(0, max(b1[0], b2[0]) - min(b1[2], b2[2]))
        dy = max(0, max(b1[1], b2[1]) - min(b1[3], b2[3]))
        edge_dist = math.sqrt(dx**2 + dy**2)
        h1, w1 = b1[3] - b1[1], b1[2] - b1[0]
        h2, w2 = b2[3] - b2[1], b2[2] - b2[0]
        size1 = min(h1, w1)
        size2 = min(h2, w2)
        avg_size = (size1+size2)/2
        normalized_dist = edge_dist/max(avg_size, 1e-5)

        if h1 > w1 and h2 > w2:
            normalized_dist = math.sqrt((dx*0.5)**2 + dy**2)/avg_size

        return normalized_dist

    def _group_boxes_manga(self, text_boxes: list[Text_Box], *, regions=None, region_status=None,
                          merge_guard=None, original_pixels=None, reverse_ids=()):
        if not text_boxes: return []

        if regions is None:
            regions, region_status = self._manga_regions(text_boxes)
        clusters = [[i] for i in range(len(text_boxes))]
        # Complete-link safety prevents a chain of locally close boxes from
        # bridging distant blocks. A strict local edge is still required.
        while True:
            candidates = []
            for a, first in enumerate(clusters):
                for b in range(a + 1, len(clusters)):
                    second = clusters[b]
                    pairs = [(i, j) for i in first for j in second]
                    boxes = [text_boxes[i] for i in first+second]
                    aligned = aligned_dialogue_rows(boxes, original_pixels,
                        reverse=all(box.box_id in reverse_ids for box in boxes))
                    if not aligned and not all(self._manga_compatible(text_boxes[i], text_boxes[j],
                                                     relaxed=True) for i, j in pairs):
                        continue
                    known = {regions[i][0] for i in first + second if i in regions}
                    if len(known) > 1:
                        continue
                    local = [(i, j) for i, j in pairs
                             if self._manga_compatible(text_boxes[i], text_boxes[j])]
                    if aligned and not local:
                        local = pairs
                    if local:
                        if merge_guard is not None and not merge_guard(
                                [text_boxes[i] for i in first], [text_boxes[i] for i in second]):
                            continue
                        distance = min(self._calc_edge_dist(text_boxes[i], text_boxes[j])
                                       for i, j in local)
                        candidates.append((distance, a, b))
            if not candidates:
                break
            _, a, b = min(candidates)
            clusters[a].extend(clusters.pop(b))

        groups = []
        for indices in clusters:
            boxes = [text_boxes[i] for i in indices]
            direction = self._manga_direction(boxes[0])
            # Vertical manga columns read right-to-left; horizontal rows read
            # top-to-bottom, then left-to-right. Bucket jittered row/column starts.
            scale = statistics.median(min(b.bbox[2] - b.bbox[0],
                                          b.bbox[3] - b.bbox[1]) for b in boxes)
            axis = 0 if direction == "vertical" else 1
            bands = []
            for box in sorted(boxes, key=lambda b: (b.bbox[axis], b.bbox[1-axis],
                                                     str(b.box_id))):
                if not bands or box.bbox[axis] - bands[-1][0] > max(1, scale * .5):
                    bands.append((box.bbox[axis], []))
                bands[-1][1].append(box)
            if direction == "vertical":
                bands.reverse()
            ordered = [box for _, band in bands for box in
                       sorted(band, key=lambda b: (b.bbox[1-axis], str(b.box_id)))]
            supported = [i for i in indices if i in regions]
            method = ("region_geometry" if len(supported) == len(indices)
                      else "mixed" if supported else "geometry_fallback")
            groups.append(Text_Group(
                ordered, method=method,
                status="singleton" if len(indices) == 1 else "grouped",
                direction=direction,
                metadata={"source_indices": tuple(indices),
                          "region_status": region_status,
                          "regions": {i: regions[i] for i in supported},
                          "policy": "complete_link_geometry_v1"}))
        # Page order: top-to-bottom with right-to-left ties (manga convention).
        groups.sort(key=lambda g: (min(b.bbox[1] for b in g.group),
                                   -max(b.bbox[2] for b in g.group),
                                   min(g.metadata["source_indices"])))
        return groups

    @staticmethod
    def _manga_direction(box):
        x1, y1, x2, y2 = box.bbox
        if x2 <= x1 or y2 <= y1:
            return "unknown"
        if y2 - y1 >= 1.3 * (x2 - x1):
            return "vertical"
        if x2 - x1 >= 1.3 * (y2 - y1):
            return "horizontal"
        return "unknown"

    def _manga_compatible(self, first, second, relaxed=False):
        direction = self._manga_direction(first)
        if direction == "unknown" or direction != self._manga_direction(second):
            return False
        a, b = first.bbox, second.bbox
        aw, ah = a[2] - a[0], a[3] - a[1]
        bw, bh = b[2] - b[0], b[3] - b[1]
        sa, sb = min(aw, ah), min(bw, bh)
        if max(sa, sb) > 1.6 * min(sa, sb):
            return False
        scale = min(sa, sb)
        dx = max(0, max(a[0], b[0]) - min(a[2], b[2]))
        dy = max(0, max(a[1], b[1]) - min(a[3], b[3]))
        ox = max(0, min(a[2], b[2]) - max(a[0], b[0])) / min(aw, bw)
        oy = max(0, min(a[3], b[3]) - max(a[1], b[1])) / min(ah, bh)
        if direction == "vertical":
            columns = (oy >= .6 and abs(a[1] - b[1]) <= 1.5 * scale
                       and dx <= (4 if relaxed else 1.8) * scale)
            fragments = ox >= .7 and dy <= .8 * scale
            if fragments and oy <= .3 and not columns:
                # The bounding rectangles of slanted columns can touch even
                # when the actual ends belong to different lines of print.
                upper, lower = (first, second) if a[1] < b[1] else (second, first)
                if len(upper.poly) == len(lower.poly) == 4:
                    bottom = sorted(upper.poly, key=lambda pt: pt[1])[-2:]
                    top = sorted(lower.poly, key=lambda pt: pt[1])[:2]
                    offset = abs(sum(p[0] for p in bottom) - sum(p[0] for p in top)) / 2
                    width = min(abs(bottom[1][0] - bottom[0][0]), abs(top[1][0] - top[0][0]))
                    fragments = offset <= .45 * width
            return columns or fragments
        rows = (ox >= .55 and abs(a[0] - b[0]) <= 2 * scale
                and dy <= (2.5 if relaxed else 1.3) * scale)
        fragments = oy >= .7 and dx <= .8 * scale
        return rows or fragments

    def _manga_regions(self, text_boxes, *, image=None, include_uncertain=False):
        """Accept only enclosed white regions strongly containing OCR polygons.

        Removing OCR ink from the Otsu mask exposes bubble interiors without
        treating open page background or large panel interiors as bubbles.
        Failure to obtain trustworthy evidence never drops an input box.
        """
        if image is None:
            image = cv2.imread(self.image_path)
        if image is None:
            return {}, "image_unavailable"
        gray_scale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, ink = cv2.threshold(
                gray_scale,
                0,
                255,
                cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
                )

        text_mask = np.zeros_like(gray_scale, dtype=np.uint8)

        for box in text_boxes:
            if not include_uncertain and not box.text.strip(): continue

            poly = box.poly.astype(np.int32)
            cv2.fillPoly(text_mask, [poly], 255)

        free = cv2.bitwise_not(cv2.bitwise_and(ink, cv2.bitwise_not(text_mask)))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=8)
        height, width = gray_scale.shape
        regions = {}
        for i, box in enumerate(text_boxes):
            if not include_uncertain and (not box.text.strip() or box.confidence < .5):
                continue
            x1, y1, x2, y2 = box.bbox
            if x1 < 0 or y1 < 0 or x2 >= width or y2 >= height or x2 <= x1 or y2 <= y1:
                continue
            # Local raster avoids a full-page allocation for every OCR polygon.
            polygon = box.poly.astype(np.int32) - np.array([x1, y1])
            mask = np.zeros((y2-y1+1, x2-x1+1), dtype=np.uint8)
            cv2.fillPoly(mask, [polygon], 255)
            values = labels[y1:y2+1, x1:x2+1][mask != 0]
            if not len(values):
                continue
            votes = np.bincount(values, minlength=count)
            label = int(np.argmax(votes[1:]) + 1) if count > 1 else 0
            if label == 0:
                continue
            confidence = float(votes[label] / len(values))
            x, y, w, h, area = stats[label]
            box_area = (x2-x1) * (y2-y1)
            if (confidence >= .9 and x > 0 and y > 0
                    and x+w < width and y+h < height
                    and area >= box_area and area <= 30 * box_area
                    and area / (w*h) >= .55):
                regions[i] = (label, confidence)
        return regions, "region_analysis_complete"

    def _group_boxes_proximity(self, text_boxes: list[Text_Box]):
        if not text_boxes: return []

        n = len(text_boxes)
        dist_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(i+1, n):
                d = self._calc_edge_dist(text_boxes[i], text_boxes[j])
                dist_matrix[i, j] = d
                dist_matrix[j, i] = d

        db = DBSCAN(eps=1.1, min_samples=1, metric='precomputed').fit(dist_matrix)
        labels = db.labels_
        next_unique_id = max(labels) + 1 if len(labels) > 0 else 0

        grouped_results = {}
        for idx, label in enumerate(labels):
            if label == -1:
                target_id = next_unique_id
                next_unique_id += 1
            else:
                target_id = label

            if target_id not in grouped_results:
                grouped_results[target_id] = []
            grouped_results[target_id].append(text_boxes[idx])

        return [Text_Group(group) for group in grouped_results.values()]


def analyze_manga_regions(text_boxes, image, *, include_uncertain=True):
    """Engine-free original-image evidence, keyed by input index; never human review."""
    if image is None:
        return {}, "image_unavailable"
    return GroupingMixin()._manga_regions(text_boxes, image=image, include_uncertain=include_uncertain)


def group_manga_boxes(text_boxes, *, regions=None, region_status="image_unavailable", merge_guard=None, original_pixels=None, reverse_ids=()):
    """Reuse complete-link grouping/order with explicit evidence and no file/engine I/O."""
    return GroupingMixin()._group_boxes_manga(text_boxes, regions={} if regions is None else regions,
                                             region_status=region_status, merge_guard=merge_guard,
                                             original_pixels=original_pixels, reverse_ids=reverse_ids)
