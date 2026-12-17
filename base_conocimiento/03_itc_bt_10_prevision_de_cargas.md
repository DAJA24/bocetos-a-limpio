# ITC-BT-10: previsión de cargas de los servicios generales

Fuente: resumen propio del REBT, ITC-BT-10. Sirve para entender por qué un cuadro lleva el IGA que lleva.

## Qué son los servicios generales

La carga de los servicios generales de un edificio es la suma de la potencia de ascensores y aparatos elevadores, centrales de calor y frío, grupos de presión, alumbrado de portal, caja de escalera y espacios comunes, y todo el servicio eléctrico general del edificio. Se suma sin aplicar coeficiente de simultaneidad (simultaneidad igual a 1).

## Ascensores

Si no se conoce la potencia del ascensor, la ITC-BT-10 da valores orientativos según el tipo: ITA-1 (400 kg, 0,63 m/s) 4,5 kW; ITA-2 (400 kg, 1 m/s) 7,5 kW; ITA-3 (630 kg, 1 m/s) 11,5 kW; ITA-4 (1000 kg, 1 m/s) 18,5 kW; ITA-5 (1000 kg, 1,6 m/s) 29,5 kW; ITA-6 (1000 kg, 2,5 m/s) 46 kW. Con esas potencias, un ascensor normal de comunidad va con magnetotérmico de 4x16 a 4x32 A; en el archivo el más habitual es 4x25 A.

## Alumbrado de zonas comunes

Para el alumbrado se prevén unos vatios por metro cuadrado: en portal y otros espacios comunes 15 W/m² con incandescencia u 8 W/m² con fluorescencia; en la caja de escalera 7 W/m² con incandescencia o 4 W/m² con fluorescencia. Con LED la potencia real es mucho menor, pero los circuitos de alumbrado se siguen haciendo de 2x10 A.

## Garajes

En garajes se prevén 10 W/m² si la ventilación es natural y 20 W/m² si es forzada (con extractores), con un mínimo de 3.450 W a 230 V por garaje. Los garajes con ventilación forzada son los que llevan cuadro con extracción y, a menudo, cuadro propio.

## Del cálculo al IGA

La potencia prevista del cuadro marca la intensidad y con ella el calibre del IGA: en trifásico I = P / (raíz de 3 x 400 V x cos phi). Por eso los cuadros con más circuitos de fuerza (de 4 polos) llevan IGA más grande, y es lo que ha aprendido el modelo de regresión del IGA: cada circuito de 4 polos más sube el IGA estimado unos 3,5 A.
