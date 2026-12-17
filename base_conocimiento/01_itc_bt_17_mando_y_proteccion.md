# ITC-BT-17: dispositivos generales de mando y protección

Fuente: resumen propio del Reglamento Electrotécnico para Baja Tensión (RD 842/2002), ITC-BT-17, y de cómo lo aplicamos en los cuadros de comunidades.

## Qué lleva un cuadro como mínimo

Todo cuadro de distribución lleva, como dispositivos generales: un interruptor general automático (IGA) de corte omnipolar que permite accionarlo a mano y protege contra sobrecargas y cortocircuitos, uno o varios interruptores diferenciales para proteger contra contactos indirectos, y un dispositivo de protección contra sobreintensidades (magnetotérmico) por cada circuito interior. El orden en el esquema es siempre: acometida, IGA, diferenciales y debajo de cada diferencial sus magnetotérmicos con el rótulo del circuito.

## El interruptor general automático (IGA)

El IGA corta todos los polos a la vez (corte omnipolar) y es independiente del interruptor de control de potencia. Su poder de corte tiene que ser suficiente para la intensidad de cortocircuito que pueda haber donde se instala, y como mínimo de 4.500 A. El calibre del IGA se elige por la potencia prevista del cuadro, no hay un valor fijo para todos: en los cuadros de servicios comunes del archivo los más habituales son 2x25 A, 4x32 A y 4x40 A, y en los generales 4x40 A, 4x32 A y 4x63 A.

## Cuadros sin IGA

Un cuadro que cuelga de otro cuadro (un secundario o el cuadro de un ascensor alimentado desde el general) puede no llevar IGA propio, porque la protección general está aguas arriba, en el magnetotérmico de la línea que lo alimenta. En el archivo, la mitad de los cuadros de ascensor no llevan IGA; en los de comunes y garaje lo llevan casi siempre (86 % y 88 %).

## Dónde se coloca el cuadro

Los dispositivos generales de mando y protección se colocan lo más cerca posible del punto de entrada de la alimentación. En viviendas, la altura de los dispositivos, medida desde el suelo, está entre 1,4 y 2 m. En los cuadros de servicios comunes el cuadro tiene que quedar fuera del alcance del público, en cuarto o armario cerrado.

## Polos del IGA

Si al cuadro llegan tres fases y neutro (alimentación trifásica), el IGA es de 4 polos (4x...). Si es monofásico, de 2 polos (2x...). Un cuadro monofásico no puede tener circuitos de 4 polos: si el boceto tiene un IGA de 2 polos y algún circuito de 4 polos, uno de los dos está mal leído.
