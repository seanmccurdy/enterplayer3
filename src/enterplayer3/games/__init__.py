"""Bundled multi-genre game engines (zero external dependencies)."""
from __future__ import annotations

from enterplayer3.games import backgammon, battlesnake, gwent, hanabi, othello, splendor

GAMES = {
    "othello": othello,
    "backgammon": backgammon,
    "battlesnake": battlesnake,
    "splendor": splendor,
    "hanabi": hanabi,
    "gwent": gwent,
}
