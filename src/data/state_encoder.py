from typing import cast

import mjx
from mjx import utils
import numpy as np


class StateEncoder:
    """State encoder."""

    def __init__(self):
        self._dim = 373

    def encode(self, obs: mjx.Observation) -> np.ndarray:
        """Encode observation."""
        feature = np.zeros((34, self._dim), dtype=np.bool_)

        # Hand.
        feature[:, 0:5] = self._encode_hand(obs)

        # Draw.
        feature[:, 5:7] = self._encode_draw(obs)

        # Shanten.
        feature[:, 7:15] = self._encode_shanten(obs)

        # Legal Actions.
        feature[:, 15:29] = self._encode_legal_actions(obs)

        # Target Tile.
        feature[:, 29:31] = self._encode_target_tile(obs)

        # Melds.
        feature[:, 31:99] = self._encode_melds(obs)

        # Discards.
        feature[:, 99:219] = self._encode_discards(obs)

        # Doras.
        feature[:, 219:223] = self._encode_doras(obs)

        # Self Winds.
        feature[:, 223:239] = self._encode_self_winds(obs)

        # Riichis.
        feature[:, 239:243] = self._encode_riichis(obs)

        # Rankings.
        feature[:, 243:259] = self._encode_rankings(obs)

        # Points.
        feature[:, 259:339] = self._encode_points(obs)

        # Round Wind.
        feature[:, 339:343] = self._encode_round_wind(obs)

        # Round.
        feature[:, 343:347] = self._encode_round(obs)

        # Honba.
        feature[:, 347:351] = self._encode_honba(obs)

        # Kyotaku.
        feature[:, 351:355] = self._encode_kyotaku(obs)

        # Turn.
        feature[:, 355:373] = self._encode_turn(obs)

        return feature

    def _encode_hand(self, obs: mjx.Observation) -> np.ndarray:
        """Hand (5 channels)."""
        res = np.zeros((34, 5), dtype=np.bool_)
        hand = obs.curr_hand()

        for tile_type, count in enumerate(hand.closed_tile_types()):
            for i in range(count):
                if i < 4:
                    res[tile_type, i] = True

        for tile in hand.closed_tiles():
            if tile.is_red():
                res[tile.type(), 4] = True

        return res

    def _encode_draw(self, obs: mjx.Observation) -> np.ndarray:
        """Draw (2 channels)."""
        res = np.zeros((34, 2), dtype=np.bool_)

        for event in reversed(obs.events()):
            if event.type() == mjx.EventType.RIICHI and event.who() == obs.who():
                continue

            if event.type() == mjx.EventType.DRAW and event.who() == obs.who():
                tile = obs.draws()[-1]
                res[tile.type(), 0] = True

                if tile.is_red():
                    res[tile.type(), 1] = True

            break

        return res

    def _encode_shanten(self, obs: mjx.Observation) -> np.ndarray:
        """Shanten (8 channels)."""
        res = np.zeros((34, 8), dtype=np.bool_)
        hand = obs.curr_hand()
        res[:, min(hand.shanten_number() + 1, 5)] = True

        for tile_type in hand.effective_discard_types():
            res[tile_type, 6] = True

        for tile_type in hand.effective_draw_types():
            res[tile_type, 7] = True

        return res

    def _encode_legal_actions(self, obs: mjx.Observation) -> np.ndarray:
        """Legal Actions (14 channels)."""
        res = np.zeros((34, 14), dtype=np.bool_)
        action_mask = obs.action_mask() > 0
        red_tile_types = [4, 13, 22]
        chi_tile_types = [suit * 9 + number for suit in range(3) for number in range(7)]
        red_chi_tile_types = [suit * 9 + number for suit in range(3) for number in range(2, 5)]

        res[:, 0] = action_mask[0:34]
        res[red_tile_types, 1] = action_mask[34:37]
        res[:, 2] = action_mask[37:71]
        res[red_tile_types, 3] = action_mask[71:74]

        res[chi_tile_types, 4] = action_mask[74:95]
        res[red_chi_tile_types, 5] = action_mask[95:104]

        res[:, 6] = action_mask[104:138]
        res[red_tile_types, 7] = action_mask[138:141]
        res[:, 8] = action_mask[141:175]

        res[:, 9:14] = action_mask[175:180]

        return res

    def _encode_target_tile(self, obs: mjx.Observation) -> np.ndarray:
        """Target Tile (2 channels)."""
        res = np.zeros((34, 2), dtype=np.bool_)
        events = obs.events()

        if len(events) == 0 or events[-1].who() == obs.who():
            return res

        last_event = events[-1]

        if last_event.type() in [mjx.EventType.DISCARD, mjx.EventType.TSUMOGIRI]:
            tile = cast(mjx.Tile, last_event.tile())

        elif last_event.type() == mjx.EventType.ADDED_KAN:
            tile = cast(mjx.Open, last_event.open()).last_tile()

        else:
            return res

        res[tile.type(), 0] = True

        if tile.is_red():
            res[tile.type(), 1] = True

        return res

    def _encode_melds(self, obs: mjx.Observation) -> np.ndarray:
        """Melds (68 channels)."""
        res = np.zeros((34, 68), dtype=np.bool_)
        opened = [[] for _ in range(4)]
        player_red_tiles = [set() for _ in range(4)]

        for event in obs.events():
            player = event.who()
            event_type = event.type()

            if event_type in [
                mjx.EventType.CHI,
                mjx.EventType.PON,
                mjx.EventType.CLOSED_KAN,
                mjx.EventType.OPEN_KAN,
            ]:
                if len(opened[player]) >= 4:
                    continue

                tiles_count = [0] * 34

                for tile in cast(mjx.Open, event.open()).tiles():
                    tiles_count[tile.type()] += 1

                    if tile.is_red():
                        player_red_tiles[player].add(tile.type())

                opened[player].append(tiles_count)

            elif event_type == mjx.EventType.ADDED_KAN:
                tile = cast(mjx.Open, event.open()).last_tile()

                for tiles_count in opened[player]:
                    if tiles_count[tile.type()] == 3:
                        tiles_count[tile.type()] += 1

                        if tile.is_red():
                            player_red_tiles[player].add(tile.type())

                        break

        for player in range(4):
            relative_player = (player - obs.who() + 4) % 4
            player_offset = relative_player * 17

            for meld_idx, tiles_count in enumerate(opened[player][:4]):
                meld_tile_offset = player_offset + meld_idx * 4
                tile_pos = 0

                for tile_type, count in enumerate(tiles_count):
                    for _ in range(count):
                        if tile_pos < 4:
                            res[tile_type, meld_tile_offset + tile_pos] = True
                            tile_pos += 1

            for red_tile_type in player_red_tiles[player]:
                res[red_tile_type, player_offset + 16] = True

        return res

    def _encode_discards(self, obs: mjx.Observation) -> np.ndarray:
        """Discards (120 channels)."""
        res = np.zeros((34, 120), dtype=np.bool_)
        discard_history = [[] for _ in range(4)]
        player_red_discards = [set() for _ in range(4)]
        player_tsumogiris = [set() for _ in range(4)]
        player_riichi_discards = [set() for _ in range(4)]
        is_riichi = [False] * 4

        for event in obs.events():
            player = event.who()
            event_type = event.type()

            if event_type == mjx.EventType.RIICHI:
                is_riichi[player] = True

            elif event_type in [mjx.EventType.DISCARD, mjx.EventType.TSUMOGIRI]:
                tile = cast(mjx.Tile, event.tile())
                tile_type = tile.type()
                discard_history[player].append(tile_type)

                if tile.is_red():
                    player_red_discards[player].add(tile_type)

                if event_type == mjx.EventType.TSUMOGIRI:
                    player_tsumogiris[player].add(tile_type)

                if is_riichi[player]:
                    player_riichi_discards[player].add(tile_type)

        for player in range(4):
            relative_player = (player - obs.who() + 4) % 4
            player_offset = relative_player * 30

            for discard_idx, tile_type in enumerate(discard_history[player][:27]):
                res[tile_type, player_offset + discard_idx] = True

            for tile_type in player_red_discards[player]:
                res[tile_type, player_offset + 27] = True

            for tile_type in player_tsumogiris[player]:
                res[tile_type, player_offset + 28] = True

            for tile_type in player_riichi_discards[player]:
                res[tile_type, player_offset + 29] = True

        return res

    def _encode_doras(self, obs: mjx.Observation) -> np.ndarray:
        """Doras (4 channels)."""
        res = np.zeros((34, 4), dtype=np.bool_)

        for i, dora_tile_type in enumerate(obs.doras()):
            if i < 4:
                res[dora_tile_type, i] = True

        return res

    def _encode_self_winds(self, obs: mjx.Observation) -> np.ndarray:
        """Self Winds (16 channels)."""
        res = np.zeros((34, 16), dtype=np.bool_)

        for player in range(4):
            relative_player = (player - obs.who() + 4) % 4
            relative_player_offset = relative_player * 4
            res[:, relative_player_offset + ((player - obs.dealer() + 4) % 4)] = True

        return res

    def _encode_riichis(self, obs: mjx.Observation) -> np.ndarray:
        """Riichis (4 channels)."""
        res = np.zeros((34, 4), dtype=np.bool_)

        for event in obs.events():
            if event.type() == mjx.EventType.RIICHI:
                relative_player = (event.who() - obs.who() + 4) % 4
                res[:, relative_player] = True

        return res

    def _encode_rankings(self, obs: mjx.Observation) -> np.ndarray:
        """Rankings (16 channels)."""
        res = np.zeros((34, 16), dtype=np.bool_)

        for player, ranking in enumerate(utils.rankings(obs.tens())):
            relative_player = (player - obs.who() + 4) % 4
            relative_player_offset = relative_player * 4
            res[:, relative_player_offset + ranking] = True

        return res

    def _encode_points(self, obs: mjx.Observation) -> np.ndarray:
        """Points (80 channels)."""
        res = np.zeros((34, 80), dtype=np.bool_)

        for player, point in enumerate(obs.tens()):
            relative_player = (player - obs.who() + 4) % 4
            relative_player_offset = relative_player * 20
            res[:, relative_player_offset + (max(0, min(point, 59999)) // 3000)] = True

        return res

    def _encode_round_wind(self, obs: mjx.Observation) -> np.ndarray:
        """Round Wind (4 channels)."""
        res = np.zeros((34, 4), dtype=np.bool_)
        res[:, obs.round() // 4] = True

        return res

    def _encode_round(self, obs: mjx.Observation) -> np.ndarray:
        """Round (4 channels)."""
        res = np.zeros((34, 4), dtype=np.bool_)
        res[:, obs.round() % 4] = True

        return res

    def _encode_honba(self, obs: mjx.Observation) -> np.ndarray:
        """Honba (4 channels)."""
        res = np.zeros((34, 4), dtype=np.bool_)
        honba = obs.honba()
        res[:, min(honba, 3)] = True

        return res

    def _encode_kyotaku(self, obs: mjx.Observation) -> np.ndarray:
        """Kyotaku (4 channels)."""
        res = np.zeros((34, 4), dtype=np.bool_)
        kyotaku = obs.kyotaku() + sum(1 for event in obs.events() if event.type() == mjx.EventType.RIICHI_SCORE_CHANGE)
        res[:, min(kyotaku, 3)] = True

        return res

    def _encode_turn(self, obs: mjx.Observation) -> np.ndarray:
        """Turn (18 channels)."""
        res = np.zeros((34, 18), dtype=np.bool_)
        draw_count = 0

        for event in obs.events():
            if event.type() == mjx.EventType.DRAW:
                draw_count += 1

        turn = draw_count // 4
        res[:, min(turn, 17)] = True

        return res
