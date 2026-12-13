"""Outils de l'agent, tous en LECTURE SEULE : ils analysent du texte, sans reseau ni ecriture."""
from .registre import Outil, construire_registre, executer_outil

__all__ = ["Outil", "construire_registre", "executer_outil"]
