import { describe, expect, it, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { useState } from 'react';
import { AngleSpecInput } from './AngleSpecInput';
import { Colorbar } from './Colorbar';
import { FreqInput, NumInput, StatusBadge } from './ui';
import { angleForm, type AngleForm } from '../lib/jobForm';

describe('NumInput', () => {
  it('commits valid numbers, accepts decimal comma, flags invalid text', () => {
    const onChange = vi.fn();
    render(<NumInput aria-label="x" value={1} onChange={onChange} />);
    const input = screen.getByLabelText('x');
    fireEvent.change(input, { target: { value: '2,5' } });
    expect(onChange).toHaveBeenLastCalledWith(2.5);
    fireEvent.change(input, { target: { value: 'abc' } });
    expect(input).toHaveClass('invalid');
    expect(onChange).toHaveBeenCalledTimes(1);
  });
});

describe('FreqInput', () => {
  it('shows the value in the best unit and converts back to Hz', async () => {
    const onChange = vi.fn();
    const user = userEvent.setup();
    render(<FreqInput valueHz={3e8} onChange={onChange} />);
    expect(screen.getByLabelText('Frekans')).toHaveValue('300');
    expect(screen.getByLabelText('Birim')).toHaveValue('MHz');
    await user.selectOptions(screen.getByLabelText('Birim'), 'GHz');
    // the number is kept and re-interpreted in the new unit: 300 MHz -> 300 GHz
    expect(onChange).toHaveBeenLastCalledWith(300e9);
    fireEvent.change(screen.getByLabelText('Frekans'), { target: { value: '1.5' } });
    expect(onChange).toHaveBeenLastCalledWith(1.5e9);
  });

  function Harness({ initial }: { initial: number }) {
    const [hz, setHz] = useState(initial);
    return (
      <>
        <FreqInput valueHz={hz} onChange={setHz} />
        <output data-testid="hz">{hz}</output>
      </>
    );
  }

  it('re-interprets the typed number when the unit changes (1 MHz -> 1 GHz)', async () => {
    const user = userEvent.setup();
    render(<Harness initial={1e6} />);
    expect(screen.getByLabelText('Frekans')).toHaveValue('1');
    await user.selectOptions(screen.getByLabelText('Birim'), 'GHz');
    expect(screen.getByLabelText('Frekans')).toHaveValue('1');
    expect(screen.getByLabelText('Birim')).toHaveValue('GHz');
    expect(screen.getByTestId('hz')).toHaveTextContent('1000000000');
    await user.selectOptions(screen.getByLabelText('Birim'), 'Hz');
    expect(screen.getByLabelText('Frekans')).toHaveValue('1');
    expect(screen.getByTestId('hz')).toHaveTextContent(/^1$/);
  });

  it('picks the best unit again when the value changes from outside', () => {
    const { rerender } = render(<FreqInput valueHz={3e8} onChange={() => {}} />);
    rerender(<FreqInput valueHz={1e9} onChange={() => {}} />);
    expect(screen.getByLabelText('Birim')).toHaveValue('GHz');
    expect(screen.getByLabelText('Frekans')).toHaveValue('1');
  });
});

describe('AngleSpecInput', () => {
  function Harness() {
    const [v, setV] = useState<AngleForm>(angleForm({ mode: 'range', start: 0, stop: 180, step: 1 }));
    return <AngleSpecInput label="Theta" value={v} onChange={setV} />;
  }
  it('shows the expanded count and switches mode', async () => {
    const user = userEvent.setup();
    render(<Harness />);
    expect(screen.getByText('181 adet')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Liste' }));
    const list = screen.getByRole('textbox', { name: 'Theta' });
    fireEvent.change(list, { target: { value: '0, 30, 60' } });
    expect(screen.getByText('3 adet')).toBeInTheDocument();
    fireEvent.change(list, { target: { value: 'x' } });
    expect(screen.getByText('Açı aralığı geçersiz.')).toBeInTheDocument();
  });
});

describe('small display components', () => {
  it('StatusBadge uses Turkish labels', () => {
    render(<StatusBadge status="running" />);
    expect(screen.getByText('Çalışıyor')).toBeInTheDocument();
  });
  it('Colorbar shows min/max labels', () => {
    render(<Colorbar colormap="jet" lo={0} hi={5.73e-3} title="|J|" />);
    expect(screen.getByText('0.00573')).toBeInTheDocument();
    expect(screen.getByText('0')).toBeInTheDocument();
  });
});
