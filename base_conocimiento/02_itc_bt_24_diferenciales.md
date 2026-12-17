# ITC-BT-24: protección contra contactos indirectos (diferenciales)

Fuente: resumen propio del REBT, ITC-BT-24, ITC-BT-25 e ITC-BT-28, con los criterios que seguimos en la oficina.

## Para qué sirve el diferencial

El interruptor diferencial corta el circuito cuando detecta una fuga de corriente a tierra mayor que su sensibilidad. Protege a las personas contra los contactos indirectos (tocar una masa que se ha puesto en tensión por un fallo de aislamiento). En el esquema TT, el habitual en edificios, la condición es Ra x Ia <= U, donde Ra es la resistencia de la toma de tierra más la de los conductores de protección, Ia la corriente que hace actuar el diferencial (su sensibilidad) y U la tensión de contacto límite: 50 V en locales secos y 24 V en locales húmedos.

## Sensibilidad: 30 mA, 300 mA o 500 mA

Los diferenciales de 30 mA son de alta sensibilidad y protegen también contra contactos directos de forma complementaria. Se ponen en alumbrado, emergencias, enchufes y telecomunicaciones. Los de 300 mA y 500 mA se usan para fuerza (motores de ascensor, extracción, bombas, grupos de presión) cuando la toma de tierra es buena, porque los motores tienen fugas normales que dispararían uno de 30 mA. En el archivo, el 93 % de los alumbrados, el 88 % de las emergencias y el 89 % de los enchufes cuelgan de diferenciales de 30 mA; los ascensores se reparten entre 30 mA (50 %), 300 mA (32 %) y 500 mA (18 %).

## Enchufes siempre con 30 mA

Las tomas de corriente de uso general tienen que ir protegidas por diferencial de alta sensibilidad, de 30 mA como máximo. Un circuito de enchufes colgando de un diferencial de 300 mA es un error, no un aviso.

## Calibre del diferencial

El diferencial no está pensado para cortar sobrecargas: lo protege el magnetotérmico que tiene delante. Por eso en la oficina el calibre del diferencial es igual o mayor que el de cualquier magnetotérmico que cuelga de él. Un diferencial de 2x25 A con un circuito de 2x32 A debajo está mal. También tiene que tener al menos los mismos polos: un circuito de 4 polos no puede colgar de un diferencial de 2 polos.

## Cuántos circuitos por diferencial

No hay un número fijo en los cuadros de comunes, pero repartimos los circuitos para que un disparo no deje a oscuras toda la escalera: el alumbrado normal y el de emergencia no deberían depender del mismo diferencial si se puede evitar. En viviendas con electrificación elevada se pone un diferencial adicional por cada cinco circuitos (ITC-BT-25). En el archivo lo más común es un circuito por diferencial (fuerza) o entre 2 y 4 (alumbrado y enchufes).
