use std::ops::Range;

use super::Tensor;
use crate::{Shape, Strides};

/// Представление тензора для чтения
pub struct TensorView<'a, T> {
    data: &'a [T],
    /// Смещение от начала data в элементах
    offset: usize,
    shape: Shape,
    strides: Strides,
}

impl<'a, T> TensorView<'a, T> {
    /// Возвращает форму представления
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Возвращает шаги представления в элементах исходного буфера
    pub fn strides(&self) -> &Strides {
        &self.strides
    }

    /// Фиксирует координату `index` на оси `axis` и возвращает представление без этой оси
    pub fn select_axis(&self, axis: usize, index: usize) -> Option<Self> {
        // Если оси нет или index достигает её размера, вернём None
        let axis_size = *self.shape.dims().get(axis)?;
        if index >= axis_size {
            return None;
        }

        // Отсчитываем шаги выбранной оси от начала текущего представления
        let new_offset = self
            .offset
            .checked_add(self.strides.as_slice().get(axis)?.checked_mul(index)?)?;

        // Удалим одну позицию из обоих списков
        let mut dims = self.shape.dims().to_vec();
        dims.remove(axis);

        let new_shape = Shape::new(dims).ok()?;
        let new_strides = self.strides.without_axis(axis);

        Some(Self {
            data: self.data, // ссылка на исходный срез
            offset: new_offset,
            shape: new_shape,
            strides: new_strides,
        })
    }

    /// Возвращает ссылку на элемент представления по координатам
    pub fn get(&self, coords: &[usize]) -> Option<&'a T> {
        // При неверном числе координат или пустом представлении возвращаем None
        if coords.len() != self.shape.rank() || self.shape.numel() == 0 {
            return None;
        }

        // Для каждой оси прибавляем к текущему смещению координату, умноженную на шаг этой оси
        let index = coords
            .iter()
            .zip(self.shape.dims())
            .zip(self.strides.as_slice())
            .try_fold(self.offset, |offset, ((&coord, &dim), &stride)| {
                if coord >= dim {
                    return None;
                }

                offset.checked_add(coord.checked_mul(stride)?)
            })?;

        self.data.get(index)
    }

    /// Возвращает срез, если элементы представления лежат подряд в порядке обхода
    pub fn as_slice(&self) -> Option<&'a [T]> {
        // У пустого представления смещение может оказаться за концом буфера
        if self.shape.numel() == 0 {
            return Some(&[]);
        }

        // Начинаем с последней оси и шага 1 между соседними элементами среза
        let len = self
            .shape
            .dims()
            .iter()
            .zip(self.strides.as_slice())
            .rev()
            .try_fold(1_usize, |expected_stride, (&dim, &stride)| {
                // У оси длины 1 единственная координата, поэтому подходит любой шаг
                if dim > 1 && stride != expected_stride {
                    return None;
                }

                // Длина блока по проверенным осям задаёт шаг для следующей оси
                expected_stride.checked_mul(dim)
            })?;

        // Смещение + число элементов указывает на позицию сразу за срезом
        let end = self.offset.checked_add(len)?;
        self.data.get(self.offset..end)
    }

    /// Выбирает диапазон по оси с положительным шагом и сохраняет число осей
    pub fn slice_axis(&self, axis: usize, range: Range<usize>, step: usize) -> Option<Self> {
        // Проверка оси и границы
        let axis_size = *self.shape.dims().get(axis)?;
        if step == 0 || range.start > range.end || range.end > axis_size {
            return None;
        }

        // В диапазон 0..3 с шагом 2 попадают координаты 0 и 2
        let axis_len = range.len().div_ceil(step);
        let mut dims = self.shape.dims().to_vec();
        dims[axis] = axis_len;
        let new_shape = Shape::new(dims).ok()?;

        // Начало и шаг
        let mut offset = self.offset;
        let mut stride = self.strides.as_slice()[axis];
        if new_shape.numel() > 0 {
            // Начало диапазона отсчитывается от текущего представления
            offset = offset.checked_add(range.start.checked_mul(stride)?)?;

            // Расстояние до следующего элемента нужно только при двух и более координатах
            if axis_len > 1 {
                stride = stride.checked_mul(step)?;
            }
        }

        Some(Self {
            data: self.data,
            offset,
            shape: new_shape,
            strides: self.strides.with_axis_step(axis, stride),
        })
    }

    /// Возвращает представление с осями в порядке, заданном их исходными номерами
    pub fn permute_axes(&self, axes: &[usize]) -> Option<Self> {
        // Каждая исходная ось должна встретиться ровно один раз
        let rank = self.shape.rank();
        if axes.len() != rank {
            return None;
        }

        let mut seen = vec![false; rank];
        for &axis in axes {
            let seen_axis = seen.get_mut(axis)?;
            if *seen_axis {
                return None;
            }
            *seen_axis = true;
        }

        // Размер и текущий шаг каждой оси переставляются вместе
        let dims = axes.iter().map(|&axis| self.shape.dims()[axis]).collect();
        let shape = Shape::new(dims).ok()?;
        let strides = self.strides.permuted(axes);

        // Сохраняем буфер и начало текущего представления
        Some(Self {
            data: self.data,
            offset: self.offset,
            shape,
            strides,
        })
    }

    /// Возвращает непрерывное представление с новой формой без копирования элементов
    pub fn reshape(&self, new_shape: Shape) -> Option<Self> {
        if self.shape.numel() != new_shape.numel() {
            return None;
        }

        // Плотные шаги сохраняют порядок чтения, если элементы лежат подряд
        self.as_slice()?;

        let strides = Strides::from_shape(&new_shape).ok()?;

        // Сохраняем начало среза в исходном буфере
        Some(Self {
            data: self.data,
            offset: self.offset,
            shape: new_shape,
            strides,
        })
    }

    /// Перебирает позиции в исходном буфере, оставляя выбранную ось для обхода внутри группы
    fn offsets(&self, axis: Option<usize>) -> impl Iterator<Item = usize> {
        let dims = self.shape.dims();
        let steps = self.strides.as_slice();
        let mut coords = vec![0; dims.len()];
        let mut offset = self.offset;
        let mut done = self.shape.numel() == 0;

        std::iter::from_fn(move || {
            if done {
                return None;
            }

            // Перебираем координаты справа налево, как разряды счётчика
            let current = offset;
            for i in (0..dims.len()).rev() {
                if Some(i) == axis {
                    continue;
                }

                if coords[i] + 1 < dims[i] {
                    coords[i] += 1;
                    offset += steps[i];
                    return Some(current);
                }

                // При переносе влево возвращаемся к началу текущей оси
                offset -= coords[i] * steps[i];
                coords[i] = 0;
            }

            done = true;
            Some(current)
        })
    }

    /// Читает элементы в том порядке, в котором они попадут в плотную копию
    pub(super) fn elements(&self) -> impl Iterator<Item = &'a T> {
        self.offsets(None).map(|offset| &self.data[offset])
    }

    /// Перебирает группы по остальным осям и читает каждую с шагом выбранной оси
    pub(super) fn groups(&self, axis: usize) -> impl Iterator<Item = impl Iterator<Item = &'a T>> {
        let count = self.shape.dims()[axis];
        let step = self.strides.as_slice()[axis];

        self.offsets(Some(axis))
            .map(move |start| (0..count).map(move |pos| &self.data[start + pos * step]))
    }

    /// Копирует элементы в собственный плотный тензор в порядке обхода
    pub fn to_tensor(&self) -> Option<Tensor<T>>
    where
        T: Clone,
    {
        let numel = self.shape.numel();
        let mut values = Tensor::<T>::reserve_buffer(numel).ok()?;

        if let Some(data) = self.as_slice() {
            values.extend_from_slice(data);
        } else {
            values.extend(self.elements().cloned());
        }

        Tensor::from_vec(self.shape.clone(), values).ok()
    }
}

impl<T> Tensor<T> {
    /// Заимствует все элементы тензора для чтения
    pub fn view(&self) -> TensorView<'_, T> {
        TensorView::<'_, T> {
            data: self.as_slice(), // Срез всех значений
            offset: 0_usize,       // индекс, с которого начинается представление
            shape: self.shape().clone(),
            strides: self.strides().clone(),
        }
    }
}
