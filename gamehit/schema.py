from typing import Literal, Annotated
from pydantic import BaseModel, ConfigDict, Field

GENRES = ['Action', 'Adventure', 'Horror', 'Platformer', 'Puzzle', 'RPG', 'Racing', 'Shooter', 'Simulation', 'Sports', 'Strategy', 'Survival']
ENGINES = ['Custom engine', 'GameMaker', 'Godot', 'Other', 'Unity', 'Unreal Engine']
COLUMNS = {
    'name': 'Название игры',
    'genre': 'Жанр',
    'year': 'Год выпуска',
    'indie': 'Инди-игра',
    'team': 'Размер команды',
    'price': 'Цена в долларах',
    'multi': 'Многопользовательский режим',
    'early': 'Ранний доступ',
    'controller': 'Поддержка контроллеров',
    'languages': 'Количество поддерживаемых языков',
    'size': 'Размер игры (ГБ)',
    'wish': 'Добавления в список желаемого (тыс.)',
    'views': 'Просмотры трейлера (тыс.)',
    'engine': 'Игровой движок',
    'age': 'Возрастное ограничение',
    'budget': 'Бюджет издателя (тыс.)',
}
REQUIRED = ('indie', 'multi', 'early')
KEY_FIELDS = ('genre', 'year', 'team', 'price', 'controller', 'languages', 'size', 'wish', 'views', 'engine', 'age', 'budget')

class GameInput(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    name: str = Field(default='Без названия', max_length=150)
    genre: Literal['Action', 'Adventure', 'Horror', 'Platformer', 'Puzzle', 'RPG', 'Racing', 'Shooter', 'Simulation', 'Sports', 'Strategy', 'Survival'] | None = None
    year: Annotated[int, Field(ge=2012, le=2025)] | None = None
    indie: Literal[0, 1]
    team: Annotated[int, Field(ge=1, le=500)] | None = None
    price: Annotated[float, Field(ge=0, le=100)] | None = None
    multi: Literal[0, 1]
    early: Literal[0, 1]
    controller: Literal[0, 1] | None = None
    languages: Annotated[int, Field(ge=1, le=40)] | None = None
    size: Annotated[float, Field(ge=0.01, le=500)] | None = None
    wish: Annotated[float, Field(ge=0, le=2000)] | None = None
    views: Annotated[float, Field(ge=0, le=10000)] | None = None
    engine: Literal['Custom engine', 'GameMaker', 'Godot', 'Other', 'Unity', 'Unreal Engine'] | None = None
    age: Literal[3, 7, 12, 16, 18] | None = None
    budget: Annotated[float, Field(ge=0, le=100000)] | None = None

    def as_record(self) -> dict:
        row = {COLUMNS[key]: value for key, value in self.model_dump().items()}
        row['Платформа'] = 'Steam'
        row['Цена в евро'] = None if self.price is None else round(0.922 * self.price, 2)
        row['Цена в фунтах'] = None if self.price is None else round(0.76985 * self.price, 2)
        return row

class BatchInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    csv: str = Field(min_length=1, max_length=2_000_000)

EXAMPLE = GameInput(name='Demo Quest', genre='RPG', year=2025, indie=1, team=12, price=15, multi=0, early=1, controller=1, languages=8, size=5.5, wish=50, views=120, engine='Unity', age=12)

class PortfolioRow(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    id: str = Field(min_length=1, max_length=500)
    name: str = Field(max_length=1000)
    probability: float = Field(ge=0, le=1)


class PortfolioReport(BaseModel):
    model_config = ConfigDict(extra='forbid')
    rows: list[PortfolioRow] = Field(min_length=1, max_length=1600)
